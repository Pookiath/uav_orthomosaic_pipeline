"""
Reconstruction parsing - Phase 6.

Converts COLMAP's binary model to text with the model_converter sub-command and
parses that, rather than reading the binary through pycolmap. The reason is
version coupling: pycolmap and the COLMAP binary must match exactly, and a
mismatch produces struct parsing errors or a hard crash when reading .bin
files. The text format is stable across versions.

This stage is cheap, so downstream modules do not need its in-memory products
cached: rerunning it takes seconds. It is the one stage where recomputing is
cheaper than caching.

Registration ratio: COLMAP may register only part of the images. A low ratio
means the model fragmented or lost images, and composing from it would produce
an incomplete mosaic, so the stage stops instead.

Intrinsics check: when the drone profile declares locked intrinsics, the focal
length in the reconstruction must match the profile. A mismatch means bundle
adjustment moved them anyway, which invalidates the accuracy assumption behind
the calibrated path.

Outputs:
  sparse_txt/{cameras,images,points3D}.txt   raw COLMAP text model
  reconstruction.json                        parsed summary and pose index
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile
from .mapping import resolve_colmap

NAME = "parse"
OUTPUTS = ["cameras.txt", "images.txt", "points3D.txt", "reconstruction.json"]

# Registration below this fraction of the input images stops the pipeline.
MIN_REGISTRATION_RATIO = 0.95
# Tolerance in pixels when checking that locked intrinsics really stayed put.
_FOCAL_TOLERANCE_PX = 0.5


def params(cfg: dict) -> dict:
    # Nothing in the configuration changes how the model is parsed; the stage
    # is invalidated purely by its upstream model.
    return {}


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "model": fingerprint(ws.stage("mapping") / "0" / "images.bin"),
        "drone_profile": fingerprint(ws.stage("preflight") / "drone_profile.json"),
    }


# ---------------------------------------------------------------------------
# parsing helpers
# ---------------------------------------------------------------------------

def quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], float)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def camera_from_params(model: str, values: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return (K, distortion coefficients) for a COLMAP camera model."""
    if model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        f, cx, cy = values[0], values[1], values[2]
        K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
        k1 = values[3] if len(values) > 3 else 0.0
        k2 = values[4] if len(values) > 4 else 0.0
        return K, np.array([k1, k2, 0.0, 0.0])
    if model in ("PINHOLE", "OPENCV"):
        fx, fy, cx, cy = values[:4]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        d = list(values[4:8]) + [0.0] * (4 - len(values[4:8]))
        return K, np.array(d[:4])
    if model == "FULL_OPENCV":
        # COLMAP order: fx fy cx cy k1 k2 p1 p2 k3 k4 k5 k6. Taking values
        # [4:9] yields (k1, k2, p1, p2, k3), which is exactly the five
        # coefficient order cv2.initUndistortRectifyMap expects, so k3 is
        # carried through undistortion instead of being truncated again.
        fx, fy, cx, cy = values[:4]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        return K, np.array(values[4:9])
    raise StageError(f"unsupported camera model: {model}")


def read_cameras(path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    cameras = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        cameras[int(parts[0])] = camera_from_params(
            parts[1], [float(v) for v in parts[4:]])
    if not cameras:
        raise StageError(f"{path} contains no camera")
    return cameras


def read_images(path: Path, cameras: dict) -> tuple[dict, dict, dict]:
    """Parse images.txt into poses, camera centres and per-image observations.

    Each image occupies two lines: pose on the first, the 2D observations with
    their 3D point ids on the second.
    """
    lines = [l for l in path.read_text(encoding="utf-8").splitlines()
             if not l.startswith("#")]
    poses, centres, observations = {}, {}, {}

    i = 0
    while i < len(lines):
        parts = lines[i].split()
        if len(parts) < 10:
            i += 1
            continue
        try:
            qw, qx, qy, qz = map(float, parts[1:5])
            tx, ty, tz = map(float, parts[5:8])
            camera_id, name = int(parts[8]), parts[9]
        except ValueError as exc:
            raise StageError(
                f"{path}: malformed image record on line {i + 1}: {exc}\n"
                f"  expected IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME"
            ) from exc
        if camera_id not in cameras:
            raise StageError(f"image {name} references unknown camera {camera_id}")

        R = quat_to_rotmat(qw, qx, qy, qz)
        t = np.array([[tx], [ty], [tz]])
        K, dist = cameras[camera_id]
        poses[name] = {"K": K, "dist": dist, "R": R, "t": t, "camera_id": camera_id}
        centres[name] = (-R.T @ t).flatten()

        point_line = lines[i + 1].split() if i + 1 < len(lines) else []
        observations[name] = [int(point_line[j]) for j in range(2, len(point_line), 3)
                              if int(point_line[j]) != -1]
        i += 2

    if not poses:
        raise StageError(f"{path} contains no registered image")
    return poses, centres, observations


def read_points(path: Path) -> dict[int, list[float]]:
    points = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        points[int(parts[0])] = [float(parts[1]), float(parts[2]), float(parts[3])]
    if not points:
        raise StageError(f"{path} contains no 3D point")
    return points


def load_reconstruction(ws: Workspace) -> dict:
    """Re-parse the text model. Used by every downstream stage instead of
    caching the arrays, because parsing is far cheaper than the alternative."""
    txt_dir = ws.stage(NAME)
    for name in ("cameras.txt", "images.txt", "points3D.txt"):
        if not (txt_dir / name).is_file():
            raise StageError(f"missing {txt_dir / name}; run the parse stage first")

    cameras = read_cameras(txt_dir / "cameras.txt")
    poses, centres, observations = read_images(txt_dir / "images.txt", cameras)
    points = read_points(txt_dir / "points3D.txt")
    return {
        "cameras": cameras, "poses": poses, "centres": centres,
        "observations": observations, "points": points,
        "point_array": np.array(list(points.values())),
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def _convert(ws: Workspace, cfg: dict, log: Log) -> Path:
    model_dir = ws.stage("mapping") / "0"
    if not (model_dir / "images.bin").is_file():
        raise StageError(f"missing {model_dir / 'images.bin'}; run the mapping "
                         f"stage first")

    txt_dir = ws.stage(NAME)
    colmap = resolve_colmap(cfg)
    proc = subprocess.run(
        [colmap, "model_converter",
         "--input_path", str(model_dir),
         "--output_path", str(txt_dir),
         "--output_type", "TXT"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise StageError(f"model_converter failed with code {proc.returncode}:\n"
                         f"{(proc.stderr or proc.stdout)[-1000:]}")
    return txt_dir


def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    profile = load_profile(ws)
    txt_dir = _convert(ws, cfg, log)

    cameras = read_cameras(txt_dir / "cameras.txt")
    first_focal = float(list(cameras.values())[0][0][0, 0])
    log.item("cameras", f"{len(cameras)}, focal {first_focal:.2f} px")

    if profile["lock_intrinsics"]:
        expected = float(profile["focal_px"])
        if abs(first_focal - expected) > _FOCAL_TOLERANCE_PX:
            raise StageError(
                f"intrinsics were not locked: reconstruction focal "
                f"{first_focal:.2f} px differs from the profile {expected:.2f} px. "
                f"Check that ba_refine_focal_length was disabled in the mapping "
                f"stage"
            )

    poses, centres, observations = read_images(txt_dir / "images.txt", cameras)
    points = read_points(txt_dir / "points3D.txt")

    n_input = len((ws.stage("preflight") / "image_names.txt")
                  .read_text(encoding="utf-8").split())
    ratio = len(poses) / max(n_input, 1)
    mean_obs = float(np.mean([len(v) for v in observations.values()]))

    log.item("poses", f"{len(poses)}/{n_input} registered ({ratio:.1%}), "
                      f"mean {mean_obs:.0f} observations per image")
    log.item("points", f"{len(points)}")

    if ratio < MIN_REGISTRATION_RATIO:
        raise StageError(
            f"only {ratio:.0%} of the images were registered. The model is "
            f"fragmented or images were lost; composing from it would produce "
            f"an incomplete mosaic"
        )

    summary = {
        "n_cameras": len(cameras),
        "focal_px": first_focal,
        "n_registered": len(poses),
        "n_input_images": n_input,
        "registration_ratio": round(ratio, 4),
        "n_points": len(points),
        "mean_observations": round(mean_obs, 1),
        "registered_images": sorted(poses),
    }
    (txt_dir / "reconstruction.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    return {k: v for k, v in summary.items() if k != "registered_images"}


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__],
                        "convert and parse the reconstruction"))
