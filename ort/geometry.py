"""
Geometry - Phase 9a.

Computes the undistorted camera matrix, the per-image homography onto the
ground plane, and the ground bounding box of the whole survey.

This stage is deliberately independent of the output resolution. Homographies
depend only on the intrinsics, the pose and the local plane frame, and the
bounding box is expressed in metres; the resolution enters only in the next
stage, when metres become pixels. That boundary is what makes the modular
layout pay off: changing the resolution reruns composition alone and reuses
everything from preflight through to here.

Homography construction: a point on the ground plane is X = X0 + a*e1 + b*e2 in
the local frame, and projects to K(R X + t). Written as a matrix, the map from
(a, b, 1) to pixels is

    H = [ K R e1 | K R e2 | K R X0 + t ]

Inverting it projects the image corners back onto the ground.

The undistortion lookup tables are not serialised: they occupy around 100 MB
and take under a second to rebuild, so storing them would be slower than
recomputing them.

Outputs:
  homographies.npz   per-image 3x3 homography, ground corners, new intrinsics
  bounds.json        ground bounding box, image size, native GSD
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import cv2

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile
from .parse import load_reconstruction
from .planes import load_planes

NAME = "geometry"
OUTPUTS = ["homographies.npz", "bounds.json"]

# alpha=0 crops the undistorted image to the largest all-valid rectangle, which
# avoids black borders bleeding into the mosaic.
_UNDISTORT_ALPHA = 0.0


def params(cfg: dict) -> dict:
    # Nothing here is configurable; the stage is invalidated only by upstream.
    return {}


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "plane_frame": fingerprint(ws.stage("planes") / "plane_frame.json"),
        "local_bases": fingerprint(ws.stage("planes") / "local_bases.npz"),
        "images_txt": fingerprint(ws.stage("parse") / "images.txt"),
        "cameras_txt": fingerprint(ws.stage("parse") / "cameras.txt"),
        "drone_profile": fingerprint(ws.stage("preflight") / "drone_profile.json"),
    }


def homography_from_basis(K: np.ndarray, R: np.ndarray, t: np.ndarray,
                          e1: np.ndarray, e2: np.ndarray, X0: np.ndarray
                          ) -> np.ndarray:
    """Map plane coordinates (a, b, 1) to pixels for one image."""
    c0 = K @ (R @ e1)
    c1 = K @ (R @ e2)
    c2 = K @ (R @ X0.reshape(3, 1) + t)
    return np.hstack([c0.reshape(3, 1), c1.reshape(3, 1), c2])


def undistort_maps(K: np.ndarray, dist: np.ndarray, width: int, height: int
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (new camera matrix, map1, map2). Cheap enough to rebuild on demand."""
    new_K, _ = cv2.getOptimalNewCameraMatrix(
        K, dist, (width, height), alpha=_UNDISTORT_ALPHA)
    map1, map2 = cv2.initUndistortRectifyMap(
        K, dist, None, new_K, (width, height), cv2.CV_32FC1)
    return new_K, map1, map2


def camera_matrices(profile: dict, model: dict) -> tuple[np.ndarray, np.ndarray]:
    """Intrinsics used for undistortion.

    The distortion coefficients come from the factory calibration when the
    intrinsics were locked, because the reconstruction never refined them.
    """
    K, dist = list(model["cameras"].values())[0]
    if profile["lock_intrinsics"] and profile.get("dist_coeffs"):
        dist = np.asarray(profile["dist_coeffs"], dtype=float)
    return np.asarray(K, dtype=float), np.asarray(dist, dtype=float)


def load_geometry(ws: Workspace) -> dict:
    """Read back this stage's products, for the compose stage."""
    out_dir = ws.stage(NAME)
    npz_path = out_dir / "homographies.npz"
    bounds_path = out_dir / "bounds.json"
    if not npz_path.is_file() or not bounds_path.is_file():
        raise StageError(f"missing {npz_path.name} or {bounds_path.name}; "
                         f"run the geometry stage first")

    data = np.load(npz_path)
    names = [str(n) for n in data["names"]]
    with open(bounds_path, encoding="utf-8") as fh:
        bounds = json.load(fh)
    return {
        "names": names,
        "homographies": {n: data["H"][i] for i, n in enumerate(names)},
        "corners": {n: data["corners"][i] for i, n in enumerate(names)},
        "new_K": data["new_K"],
        "K": data["K"],
        "dist": data["dist"],
        "bounds": bounds,
    }


def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    out_dir = ws.stage(NAME)
    profile = load_profile(ws)
    model = load_reconstruction(ws)
    planes = load_planes(ws)

    width, height = profile["image_size"]
    K, dist = camera_matrices(profile, model)
    new_K, _, _ = undistort_maps(K, dist, width, height)
    log.item("undistort", f"new focal {new_K[0, 0]:.2f} px "
                          f"(original {K[0, 0]:.2f})")

    bases = planes["local_bases"]
    corner_pixels = np.array(
        [[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]], float).T

    names, mats, corners = [], [], []
    n_missing = 0
    for name, pose in model["poses"].items():
        basis = bases.get(name)
        if basis is None:
            n_missing += 1
            continue
        e1, e2, X0 = basis
        H = homography_from_basis(new_K, pose["R"], pose["t"], e1, e2, X0)
        ground = np.linalg.inv(H) @ corner_pixels
        ground = (ground[:2] / ground[2]).T          # 4 x 2, metres in-plane

        names.append(name)
        mats.append(H)
        corners.append(ground)

    if not names:
        raise StageError("no image has both a pose and a local plane frame")
    if n_missing:
        log.warn(f"{n_missing} poses had no local plane frame and were skipped")

    all_corners = np.vstack(corners)
    a_min, b_min = all_corners.min(0)
    a_max, b_max = all_corners.max(0)
    scale = planes["scale"]

    # Extent in metres on the ground, after the similarity scale is applied.
    span_a = float((a_max - a_min) * scale)
    span_b = float((b_max - b_min) * scale)
    log.item("extent", f"{span_a:.1f} x {span_b:.1f} m over {len(names)} images")

    altitude = profile.get("flight_altitude_m") or 0.0
    native_gsd_m = altitude / new_K[0, 0] if new_K[0, 0] else None

    np.savez_compressed(
        out_dir / "homographies.npz",
        names=np.array(names), H=np.array(mats), corners=np.array(corners),
        new_K=new_K, K=K, dist=dist,
    )
    bounds = {
        "a_min": float(a_min), "a_max": float(a_max),
        "b_min": float(b_min), "b_max": float(b_max),
        "scale": scale,
        "span_a_m": span_a, "span_b_m": span_b,
        "image_width": int(width), "image_height": int(height),
        "new_focal_px": float(new_K[0, 0]),
        "native_gsd_m": native_gsd_m,
        "n_images": len(names),
    }
    (out_dir / "bounds.json").write_text(json.dumps(bounds, indent=2),
                                         encoding="utf-8")
    if native_gsd_m:
        log.detail(f"native GSD {native_gsd_m * 100:.3f} cm/px")

    return {
        "n_images": len(names),
        "n_skipped": n_missing,
        "span_a_m": round(span_a, 2),
        "span_b_m": round(span_b, 2),
        "new_focal_px": round(float(new_K[0, 0]), 2),
        "native_gsd_cm": round(native_gsd_m * 100, 4) if native_gsd_m else None,
    }


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__],
                        "compute homographies and the ground bounding box"))
