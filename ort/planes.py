"""
Ground plane fitting - Phase 7 and 8.

The two phases share a module because they are tightly coupled: phase 8 uses
the global normal and plane frame produced by phase 7 directly, and both are
fast enough that caching them separately would gain nothing.

Phase 7 fits a single ground plane to the sparse point cloud with RANSAC,
refines it by SVD on the inliers, then solves the Umeyama similarity transform
from the SfM frame to the local GPS plane. The scale should be close to one and
the residual should sit within the positioning accuracy; a scale that drifts
points at the intrinsics profile or the prior weights, while a large residual
points at match quality.

Phase 8 fits a per-image local plane from the 3D points that image observes and
corrects the global plane frame onto it. Farmland is not perfectly flat, so
this markedly reduces projection error over undulating ground. Images with too
few observations, or whose fit tilts implausibly far from the global normal,
fall back to the global frame so that a bad fit can never do damage.

Both steps involve RANSAC and iteratively reweighted fitting, so recomputing
them yields slightly different numbers. Two runs over the same data would then
disagree on the reference frame and fail to align. That is a reproducibility
concern rather than a performance one, which is why the results are serialised;
a fixed seed reduces the variation but does not remove it.

Outputs:
  plane_frame.json   global normal, plane frame, similarity transform, metrics
  local_bases.npz    per-image corrected plane frame
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile, make_projector
from .parse import load_reconstruction

NAME = "planes"
OUTPUTS = ["plane_frame.json", "local_bases.npz"]

# RANSAC settings for the global ground plane.
_RANSAC_ITERS = 2000
_RANSAC_THRESHOLD_M = 0.3
_RANSAC_SEED = 42

# Local plane refinement.
_LOCAL_MAX_ITERS = 3
_MAD_TO_SIGMA = 1.4826           # scale factor from MAD to a normal sigma
_LOCAL_MIN_THRESHOLD_M = 0.05    # floor so a perfectly flat patch keeps points

# Acceptance thresholds for the GPS consistency check.
_MAX_SCALE_DEVIATION = 0.05
_MAX_RESIDUAL_RTK_M = 1.0
_MAX_RESIDUAL_GPS_M = 3.0


def params(cfg: dict) -> dict:
    return dict(cfg["planes"])


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "reconstruction": fingerprint(ws.stage("parse") / "reconstruction.json"),
        "images_txt": fingerprint(ws.stage("parse") / "images.txt"),
        "points_txt": fingerprint(ws.stage("parse") / "points3D.txt"),
        "anchor": fingerprint(ws.stage("geopairs") / "geo_anchor.json"),
    }


# ---------------------------------------------------------------------------
# global plane
# ---------------------------------------------------------------------------

def fit_ground_plane(points: np.ndarray, log: Log) -> tuple[np.ndarray, float, float]:
    """RANSAC plane fit followed by an SVD refinement on the inliers.

    Returns (unit normal, plane offset, inlier fraction). The normal is
    oriented upwards so that later sign conventions are stable.
    """
    if len(points) < 3:
        raise StageError(f"only {len(points)} 3D points; cannot fit a plane")

    rng = np.random.default_rng(_RANSAC_SEED)
    best_count, best = 0, None
    for _ in range(_RANSAC_ITERS):
        p1, p2, p3 = points[rng.choice(len(points), 3, replace=False)]
        normal = np.cross(p2 - p1, p3 - p1)
        length = np.linalg.norm(normal)
        if length < 1e-8:
            continue
        normal = normal / length
        offset = -normal @ p1
        count = int((np.abs(points @ normal + offset) < _RANSAC_THRESHOLD_M).sum())
        if count > best_count:
            best_count, best = count, (normal, offset)

    if best is None:
        raise StageError("RANSAC found no valid plane; the point cloud may be "
                         "degenerate")

    normal, offset = best
    inliers = np.abs(points @ normal + offset) < _RANSAC_THRESHOLD_M
    subset = points[inliers]
    centre = subset.mean(0)
    _, _, vt = np.linalg.svd(subset - centre)
    normal = vt[-1]
    if normal[2] < 0:
        normal = -normal
    offset = -normal @ centre

    fraction = float(inliers.mean())
    log.item("plane", f"{int(inliers.sum())}/{len(points)} inliers ({fraction:.0%})")
    return normal, float(offset), fraction


def build_plane_frame(normal: np.ndarray, offset: float
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes plus the point of the plane closest to the
    origin. The seed axis avoids being parallel to the normal."""
    normal = normal / np.linalg.norm(normal)
    seed = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(normal, seed)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(normal, e1)
    e2 /= np.linalg.norm(e2)
    return e1, e2, -offset * normal


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Least squares similarity transform, Umeyama 1991.

    Returns (scale, rotation, translation) mapping src onto dst.
    """
    n, dim = src.shape
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    U, S, Vt = np.linalg.svd((dst_c.T @ src_c) / n)
    D = np.eye(dim)
    D[-1, -1] = np.sign(np.linalg.det(U @ Vt))     # keep a proper rotation
    R = U @ D @ Vt
    scale = np.trace(np.diag(S) @ D) / ((src_c ** 2).sum() / n)
    return float(scale), R, dst_mean - scale * R @ src_mean


def _gps_consistency(ws: Workspace, centres_sfm: dict, log: Log
                     ) -> tuple[float, np.ndarray, np.ndarray, dict]:
    anchor_path = ws.stage("geopairs") / "geo_anchor.json"
    if not anchor_path.is_file():
        raise StageError(f"missing {anchor_path}; run the geopairs stage first")
    with open(anchor_path, encoding="utf-8") as fh:
        anchor = json.load(fh)

    from .geopairs import load_positions
    to_xy = make_projector(anchor["lat0"], anchor["lon0"])
    centres_gps = {}
    for row in load_positions(ws):
        if row["filename"] not in centres_sfm:
            continue
        x, y = to_xy(row["lat"], row["lon"])
        centres_gps[row["filename"]] = np.array([x, y, row["alt"] or 0.0])

    common = sorted(set(centres_sfm) & set(centres_gps))
    if len(common) < 3:
        raise StageError(f"only {len(common)} images have both a reconstructed "
                         f"centre and a GPS fix; cannot align the frames")

    src = np.stack([centres_sfm[n] for n in common])
    dst = np.stack([centres_gps[n] for n in common])
    scale, R, t = umeyama(src, dst)
    residual = np.linalg.norm((scale * (R @ src.T)).T + t - dst, axis=1)

    stats = {
        "n_common": len(common),
        "residual_mean_m": float(residual.mean()),
        "residual_max_m": float(residual.max()),
        "residual_p95_m": float(np.percentile(residual, 95)),
    }
    log.item("gps fit", f"scale {scale:.4f}, residual mean "
                        f"{stats['residual_mean_m']:.2f} m, max "
                        f"{stats['residual_max_m']:.2f} m, over {len(common)} images")
    return scale, R, t, stats


# ---------------------------------------------------------------------------
# local planes
# ---------------------------------------------------------------------------

def fit_local_plane(points: np.ndarray, global_normal: np.ndarray,
                    min_pts: int, max_angle_deg: float
                    ) -> tuple[np.ndarray, float] | None:
    """Robust plane fit for one image, or None when it should fall back.

    Outliers are trimmed by a median absolute deviation rule rather than a
    fixed threshold, so the same code works on flat and undulating ground.
    """
    if len(points) < min_pts:
        return None

    def least_squares(subset: np.ndarray) -> tuple[np.ndarray, float]:
        centre = subset.mean(0)
        _, _, vt = np.linalg.svd(subset - centre)
        normal = vt[-1]
        if normal @ global_normal < 0:
            normal = -normal
        return normal, float(-normal @ centre)

    normal, offset = least_squares(points)
    for _ in range(_LOCAL_MAX_ITERS):
        residual = np.abs(points @ normal + offset)
        mad = np.median(np.abs(residual - np.median(residual)))
        keep = residual < max(3 * _MAD_TO_SIGMA * mad, _LOCAL_MIN_THRESHOLD_M)
        if keep.sum() < min_pts:
            break
        normal, offset = least_squares(points[keep])

    if normal @ global_normal < np.cos(np.radians(max_angle_deg)):
        return None                     # implausible tilt, treat as a bad fit
    return normal, offset


def local_frame_basis(normal_i: np.ndarray, offset_i: float, e1: np.ndarray,
                      e2: np.ndarray, X0: np.ndarray, global_normal: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slide the global plane frame along the global normal until it lies on
    the local plane, keeping the in-plane directions consistent between images."""
    denom = normal_i @ global_normal
    a = (normal_i @ e1) / denom
    b = (normal_i @ e2) / denom
    g = (offset_i + normal_i @ X0) / denom
    return e1 - a * global_normal, e2 - b * global_normal, X0 - g * global_normal


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def load_planes(ws: Workspace) -> dict:
    """Read back what this stage produced, for the geometry stage."""
    out_dir = ws.stage(NAME)
    frame_path = out_dir / "plane_frame.json"
    bases_path = out_dir / "local_bases.npz"
    if not frame_path.is_file() or not bases_path.is_file():
        raise StageError(f"missing {frame_path.name} or {bases_path.name}; "
                         f"run the planes stage first")

    with open(frame_path, encoding="utf-8") as fh:
        frame = json.load(fh)
    data = np.load(bases_path)
    names = [str(n) for n in data["names"]]
    bases = {
        name: (data["e1"][i], data["e2"][i], data["X0"][i])
        for i, name in enumerate(names)
    }
    return {
        "global_normal": np.array(frame["global_normal"]),
        "global_offset": frame["global_offset"],
        "e1": np.array(frame["e1"]), "e2": np.array(frame["e2"]),
        "X0": np.array(frame["X0"]),
        "scale": frame["scale"],
        "R_align": np.array(frame["R_align"]),
        "t_align": np.array(frame["t_align"]),
        "local_bases": bases,
    }


def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    cfg_p = cfg["planes"]
    out_dir = ws.stage(NAME)
    profile = load_profile(ws)
    model = load_reconstruction(ws)

    normal, offset, inlier_frac = fit_ground_plane(model["point_array"], log)
    e1, e2, X0 = build_plane_frame(normal, offset)

    scale, R_align, t_align, gps_stats = _gps_consistency(
        ws, model["centres"], log)

    # Acceptance is a warning rather than a hard stop: the mosaic may still be
    # usable, and the numbers are recorded for the user to judge.
    is_rtk = str(profile.get("pos_quality", "")).upper().startswith("RTK")
    max_residual = _MAX_RESIDUAL_RTK_M if is_rtk else _MAX_RESIDUAL_GPS_M
    scale_ok = abs(scale - 1) < _MAX_SCALE_DEVIATION
    residual_ok = gps_stats["residual_mean_m"] < max_residual
    if not scale_ok:
        log.warn(f"scale {scale:.4f} deviates more than "
                 f"{_MAX_SCALE_DEVIATION:.0%} from unity; check the intrinsics "
                 f"profile and the prior weights")
    if not residual_ok:
        log.warn(f"mean GPS residual {gps_stats['residual_mean_m']:.2f} m "
                 f"exceeds {max_residual:.1f} m for {profile.get('pos_quality')}; "
                 f"check the match quality")

    # Per-image local planes
    points = model["points"]
    observations = model["observations"]
    names, arr_e1, arr_e2, arr_x0 = [], [], [], []
    n_local = n_fallback = 0
    tilts = []

    for name in model["poses"]:
        ids = observations.get(name, [])
        seen = np.array([points[i] for i in ids if i in points])
        fit = (fit_local_plane(seen, normal, cfg_p["local_plane_min_pts"],
                               cfg_p["local_plane_max_angle_deg"])
               if len(seen) else None)
        if fit is None:
            b1, b2, b0 = e1, e2, X0
            n_fallback += 1
        else:
            normal_i, offset_i = fit
            b1, b2, b0 = local_frame_basis(normal_i, offset_i, e1, e2, X0, normal)
            tilts.append(np.degrees(np.arccos(min(1.0, normal_i @ normal))))
            n_local += 1
        names.append(name)
        arr_e1.append(b1)
        arr_e2.append(b2)
        arr_x0.append(b0)

    tilt_arr = np.array(tilts) if tilts else np.zeros(0)
    log.item("local", f"{n_local} fitted, {n_fallback} fell back to the global "
                      f"plane")
    if len(tilt_arr):
        log.item("tilt", f"mean {tilt_arr.mean():.2f} deg, max "
                         f"{tilt_arr.max():.2f} deg relative to the global plane")

    np.savez_compressed(
        out_dir / "local_bases.npz",
        names=np.array(names), e1=np.array(arr_e1),
        e2=np.array(arr_e2), X0=np.array(arr_x0),
    )
    frame = {
        "global_normal": normal.tolist(),
        "global_offset": offset,
        "inlier_fraction": inlier_frac,
        "e1": e1.tolist(), "e2": e2.tolist(), "X0": X0.tolist(),
        "scale": scale,
        "R_align": R_align.tolist(),
        "t_align": t_align.tolist(),
        "gps": gps_stats,
        "scale_ok": scale_ok,
        "residual_ok": residual_ok,
        "n_local": n_local,
        "n_fallback": n_fallback,
    }
    (out_dir / "plane_frame.json").write_text(
        json.dumps(frame, indent=2), encoding="utf-8")

    return {
        "plane_inlier_frac": round(inlier_frac, 4),
        "scale": round(scale, 6),
        "residual_mean_m": round(gps_stats["residual_mean_m"], 3),
        "residual_max_m": round(gps_stats["residual_max_m"], 3),
        "n_local_planes": n_local,
        "n_fallback": n_fallback,
        "tilt_mean_deg": round(float(tilt_arr.mean()), 3) if len(tilt_arr) else None,
        "tilt_max_deg": round(float(tilt_arr.max()), 3) if len(tilt_arr) else None,
        "scale_ok": scale_ok,
        "residual_ok": residual_ok,
    }


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__],
                        "fit the global and per-image ground planes"))
