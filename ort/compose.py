"""
Orthomosaic composition - Phase 9b and 10.

Warps every undistorted image onto a common ground canvas through its
homography, tile by tile. Where images overlap, the nearest-nadir rule wins:
the pixel is taken from whichever camera is horizontally closest to that ground
point, since occlusion displacement and edge distortion both grow with the
distance from nadir.

The output resolution enters here and nowhere earlier. When target_gsd_cm is
null the native resolution is used, derived from the flight altitude and the
undistorted focal length. Either way the output directory is named after the
resolution actually used, for example ortho_gsd_3p00cm or ortho_gsd_0p42cm, so
results at different resolutions coexist and switching back to an earlier one
costs nothing.

Tiling is not optional: at native resolution the canvas can reach hundreds of
millions of pixels, far beyond what fits in memory. The canvas is a memory
mapped array written tile by tile, and each tile only loads the images whose
ground bounding box intersects it, which avoids an expensive warpPerspective
per image per tile.

The undistorted image cache depends only on the intrinsics, so it lives at the
dataset level and is shared by every resolution. Neither the cache nor the .npy
canvas is copied back to persistent storage: both are large and reproducible.

Classic TIFF uses 32-bit offsets and cannot exceed 4 GB. A warning is printed
when the uncompressed size approaches that limit, suggesting a coarser
target_gsd_cm.

Output:
  ortho_gsd_<value>cm/orthomosaic_raw.tif
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import cv2

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile
from .parse import load_reconstruction
from .planes import load_planes
from .geometry import load_geometry, undistort_maps

NAME = "compose"
OUTPUTS = ["orthomosaic_raw.tif"]

RAW_NAME = "orthomosaic_raw.tif"
CANVAS_NAME = "orthomosaic_raw.npy"

# Classic TIFF cannot address beyond 4 GB; warn before getting close.
_TIFF_LIMIT_GB = 4.0
_TIFF_WARN_GB = 3.5
# Quality used when caching undistorted images; high enough to be visually
# lossless while keeping the cache close to the size of the originals.
_CACHE_JPEG_QUALITY = 97
# Mask values above this count as valid image area after warping.
_MASK_THRESHOLD = 128


def params(cfg: dict) -> dict:
    return dict(cfg["compose"])


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "homographies": fingerprint(ws.stage("geometry") / "homographies.npz"),
        "bounds": fingerprint(ws.stage("geometry") / "bounds.json"),
        "plane_frame": fingerprint(ws.stage("planes") / "plane_frame.json"),
    }


def resolve_gsd(cfg: dict, bounds: dict, profile: dict) -> tuple[float, str]:
    """Return (ground sampling distance in metres, how it was chosen)."""
    requested = cfg["compose"]["target_gsd_cm"]
    if requested is not None:
        return float(requested) / 100.0, "configured"

    native = bounds.get("native_gsd_m")
    if not native:
        raise StageError(
            "target_gsd_cm is null but the native resolution cannot be derived: "
            "the drone profile has no flight altitude or focal length"
        )
    return float(native), "native"


def _resolve_directory(cfg: dict, ws: Workspace) -> Path:
    bounds_path = ws.stage("geometry") / "bounds.json"
    if not bounds_path.is_file():
        raise StageError(f"missing {bounds_path}; run the geometry stage first")
    with open(bounds_path, encoding="utf-8") as fh:
        bounds = json.load(fh)
    gsd_m, _ = resolve_gsd(cfg, bounds, load_profile(ws))
    return ws.compose_dir(gsd_m * 100)


# ---------------------------------------------------------------------------
# undistorted image cache
# ---------------------------------------------------------------------------

class UndistortedLoader:
    """Loads an image, undistorts it, and optionally caches the result.

    The cache is keyed by file name only, because undistortion depends solely
    on the intrinsics and is therefore identical across output resolutions.
    """

    def __init__(self, ws: Workspace, map1, map2, use_cache: bool) -> None:
        self.images_dir = ws.images_dir
        self.map1, self.map2 = map1, map2
        self.use_cache = use_cache
        self.cache_dir = ws.undistorted_dir() if use_cache else None
        self.hits = self.misses = 0

    def __call__(self, name: str):
        if self.use_cache:
            cached = self.cache_dir / name
            if cached.exists():
                img = cv2.imread(str(cached))
                if img is not None:
                    self.hits += 1
                    return img

        raw = cv2.imread(str(self.images_dir / name))
        if raw is None:
            return None
        undistorted = cv2.remap(raw, self.map1, self.map2, cv2.INTER_LINEAR)
        self.misses += 1
        if self.use_cache:
            cv2.imwrite(str(self.cache_dir / name), undistorted,
                        [cv2.IMWRITE_JPEG_QUALITY, _CACHE_JPEG_QUALITY])
        return undistorted


# ---------------------------------------------------------------------------
# composition
# ---------------------------------------------------------------------------

def _canvas_transforms(bounds: dict, gsd_m: float) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Ground-to-canvas and canvas-to-ground transforms plus the canvas size.

    The vertical axis is flipped so that increasing b runs up the image, which
    matches how a map is normally displayed.
    """
    scale = bounds["scale"]
    a_min, a_max = bounds["a_min"], bounds["a_max"]
    b_min, b_max = bounds["b_min"], bounds["b_max"]

    factor = scale / gsd_m
    g2c = np.array([[factor, 0, -a_min * factor],
                    [0, -factor, b_max * factor],
                    [0, 0, 1]], float)
    width = int(np.ceil((a_max - a_min) * factor))
    height = int(np.ceil((b_max - b_min) * factor))
    return g2c, np.linalg.inv(g2c), width, height


def _check_canvas(width: int, height: int, log: Log) -> float:
    raw_gb = width * height * 3 / 1024 ** 3
    log.item("canvas", f"{width} x {height} px, {raw_gb:.2f} GB uncompressed")
    if raw_gb >= _TIFF_LIMIT_GB:
        raise StageError(
            f"the uncompressed canvas is {raw_gb:.1f} GB and cannot be written "
            f"as a classic TIFF, whose limit is {_TIFF_LIMIT_GB:.0f} GB. "
            f"Increase compose.target_gsd_cm"
        )
    if raw_gb >= _TIFF_WARN_GB:
        log.warn(f"{raw_gb:.1f} GB approaches the {_TIFF_LIMIT_GB:.0f} GB TIFF "
                 f"limit; consider a coarser compose.target_gsd_cm")
    return raw_gb


def _compose_tiles(canvas, geometry: dict, ground_centres: dict, loader,
                   mask_template, g2c, c2g, tile_size: int, log: Log) -> int:
    height, width = canvas.shape[:2]
    homographies = geometry["homographies"]
    corners = geometry["corners"]
    names = geometry["names"]

    # Ground bounding box per image, for a cheap tile intersection test.
    boxes = {n: (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max())
             for n, c in corners.items()}

    n_tx = int(np.ceil(width / tile_size))
    n_ty = int(np.ceil(height / tile_size))
    total_tiles = n_tx * n_ty
    covered_pixels = 0
    t0 = time.time()

    for ty in range(n_ty):
        for tx in range(n_tx):
            x0, y0 = tx * tile_size, ty * tile_size
            x1, y1 = min(x0 + tile_size, width), min(y0 + tile_size, height)
            tw, th = x1 - x0, y1 - y0

            # Ground extent of this tile, used to reject images quickly.
            box = c2g @ np.array([[x0, x1, x1, x0], [y0, y0, y1, y1],
                                  [1, 1, 1, 1]], float)
            box = box[:2] / box[2]
            ta0, ta1 = box[0].min(), box[0].max()
            tb0, tb1 = box[1].min(), box[1].max()

            us, vs = np.meshgrid(np.arange(tw) + x0, np.arange(th) + y0)
            pixels = np.stack([us, vs, np.ones_like(us)], -1).reshape(-1, 3).T.astype(float)
            ground = c2g @ pixels
            ground = (ground[:2] / ground[2]).T.reshape(th, tw, 2)

            tile = np.zeros((th, tw, 3), np.uint8)
            best = np.full((th, tw), np.inf, np.float32)
            n_used = 0

            for name in names:
                a0, a1, b0, b1 = boxes[name]
                if a1 < ta0 or a0 > ta1 or b1 < tb0 or b0 > tb1:
                    continue
                shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], float)
                H = shift @ g2c @ np.linalg.inv(homographies[name])

                image = loader(name)
                if image is None:
                    continue
                warped = cv2.warpPerspective(image, H, (tw, th))
                mask = cv2.warpPerspective(mask_template, H, (tw, th)) > _MASK_THRESHOLD
                if not mask.any():
                    continue

                distance = np.linalg.norm(
                    ground - ground_centres[name], axis=-1).astype(np.float32)
                take = mask & (distance < best)
                tile[take] = warped[take]
                best[take] = distance[take]
                n_used += 1

            canvas[y0:y1, x0:x1] = tile
            covered_pixels += int(np.isfinite(best).sum())

            index = ty * n_tx + tx + 1
            if index == 1 or index % 10 == 0 or index == total_tiles:
                rate = (time.time() - t0) / index
                left = rate * (total_tiles - index) / 60
                log.info(f"  tile {index}/{total_tiles}, {n_used} images"
                         + (f", ~{left:.0f} min remaining" if left >= 1 else ""))

    return covered_pixels


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    cfg_c = cfg["compose"]
    profile = load_profile(ws)
    geometry = load_geometry(ws)
    planes = load_planes(ws)
    model = load_reconstruction(ws)
    bounds = geometry["bounds"]

    gsd_m, source = resolve_gsd(cfg, bounds, profile)
    out_dir = ws.compose_dir(gsd_m * 100)
    log.item("resolution", f"{gsd_m * 100:.2f} cm/px ({source}) -> {out_dir.name}")

    g2c, c2g, width, height = _canvas_transforms(bounds, gsd_m)
    raw_gb = _check_canvas(width, height, log)

    image_w, image_h = profile["image_size"]
    _, map1, map2 = undistort_maps(geometry["K"], geometry["dist"],
                                   image_w, image_h)
    mask_template = cv2.remap(np.full((image_h, image_w), 255, np.uint8),
                              map1, map2, cv2.INTER_NEAREST)
    loader = UndistortedLoader(ws, map1, map2, cfg_c["cache_undistorted"])

    # Camera centres expressed in the global plane frame, for the nadir rule.
    e1, e2, X0 = planes["e1"], planes["e2"], planes["X0"]
    ground_centres = {}
    for name in geometry["names"]:
        centre = model["centres"].get(name)
        if centre is None:
            continue
        ground_centres[name] = np.array([(centre - X0) @ e1, (centre - X0) @ e2])
    missing = [n for n in geometry["names"] if n not in ground_centres]
    if missing:
        raise StageError(f"{len(missing)} images have a homography but no "
                         f"reconstructed centre, e.g. {missing[0]}")

    canvas_path = out_dir / CANVAS_NAME
    canvas = np.lib.format.open_memmap(
        str(canvas_path), mode="w+", dtype=np.uint8, shape=(height, width, 3))
    canvas[:] = 0

    log.info(f"composing {len(geometry['names'])} images")
    covered = _compose_tiles(canvas, geometry, ground_centres, loader,
                             mask_template, g2c, c2g, cfg_c["tile_size"], log)
    canvas.flush()

    coverage = covered / (width * height) if width and height else 0.0
    log.item("coverage", f"{coverage:.1%} of the canvas received image data")
    if loader.use_cache:
        log.detail(f"undistortion cache: {loader.hits} hits, {loader.misses} misses")

    raw_path = out_dir / RAW_NAME
    cv2.imwrite(str(raw_path), np.array(canvas),
                [cv2.IMWRITE_TIFF_COMPRESSION, cfg_c["tiff_compression"]])
    del canvas

    size_mb = raw_path.stat().st_size / 1024 ** 2
    log.item("output", f"{raw_path.name}  {size_mb:.1f} MB")

    if coverage < 0.5:
        log.warn(f"only {coverage:.0%} of the canvas is covered; the survey may "
                 f"be L-shaped or the reconstruction may be incomplete")

    return {
        "target_gsd_cm": round(gsd_m * 100, 3),
        "gsd_source": source,
        "canvas_width": width,
        "canvas_height": height,
        "uncompressed_gb": round(raw_gb, 3),
        "coverage_ratio": round(coverage, 4),
        "n_images": len(geometry["names"]),
        "file": raw_path.name,
        "file_size_mb": round(size_mb, 1),
        "cache_hits": loader.hits,
        "cache_misses": loader.misses,
    }


if __name__ == "__main__":
    import sys
    from .cli import build_parser, prepare, run_stage, FatalCheck, StageError as _SE
    from .config import ConfigError, DatasetError

    def main() -> int:
        parser = build_parser("compose the orthomosaic")
        args = parser.parse_args()
        try:
            cfg, ws, log = prepare(args)
        except (ConfigError, DatasetError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        log.head("workspace")
        for line in ws.describe().splitlines():
            log.info(line.strip())
        ws.pull()
        try:
            out_dir = _resolve_directory(cfg, ws)
            run_stage(sys.modules[__name__], cfg, ws, log,
                      force=args.force, directory=out_dir)
        except _SE as exc:
            log.error(f"{NAME}: {exc}")
            return 3
        finally:
            ws.push()
        log.head("done")
        log.info(f"total {log.elapsed():.1f}s")
        return 0

    sys.exit(main())
