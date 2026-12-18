"""
COLMAP database assembly - Phase 4.

Four steps:
  1. Create the database and import images. pycolmap reads GPS from EXIF and
     fills the pose_priors table automatically.
  2. Write the camera profile. When a factory calibration is available the
     cameras table is patched directly and the intrinsics are locked.
  3. Verify RoMa matches with MAGSAC and merge them with an index offset.
  4. Write keypoints and matches, then run geometric verification.

Why RoMa matches need their own verification: on a pair that does not actually
overlap, RoMa will invent a thousand mutually consistent wrong matches. Those
survive geometric verification because they genuinely fit some fundamental
matrix, only that matrix is meaningless. Each pair is therefore run through
MAGSAC on its own first, and pairs with too few inliers or too low an inlier
ratio are discarded whole. Discard rates around 95 percent have been observed,
which shows how many false overlaps still get past the earlier gates.

Index offsets: COLMAP stores a single keypoint array per image. SuperPoint
keypoints come first and RoMa keypoints are appended, so RoMa match indices
must be shifted by the number of keypoints already present. The offset has to
be recorded before appending, since it grows pair by pair.

pycolmap must be built from the same source as the COLMAP binary, currently
4.1.1: the two read and write the same database and the same reconstruction, so
a version mismatch surfaces as struct parsing errors. An earlier pycolmap 3.12.6
required bypassing hloc's wrapper functions, because Database.open was an
instance method there and accepted only str; 4.1.1 behaves normally and those
workarounds have been removed.

Output:
  colmap.db at the workspace root, following COLMAP's own convention
"""

from __future__ import annotations

import json
import struct
import sqlite3
from pathlib import Path

import numpy as np

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile, load_image_names

NAME = "database"
OUTPUTS = ["colmap.db"]
# The database lives at the workspace root following COLMAP's convention, so it
# needs its own metadata name instead of the per-directory default.
META_NAME = "_meta_database.json"


def directory(ws: "Workspace") -> "Path":
    return ws.root

# COLMAP stores keypoints with the pixel centre at (0.5, 0.5) while feature
# detectors report (0, 0), hence the half-pixel shift on write.
_PIXEL_ORIGIN_SHIFT = 0.5

# MAGSAC settings for the per-pair sanity check on RoMa matches.
_MAGSAC_THRESHOLD_PX = 3.0
_MAGSAC_CONFIDENCE = 0.999
_MAGSAC_MAX_ITERS = 10000

# Fixed seed so that subsampling a pair is reproducible across runs.
_SUBSAMPLE_SEED = 0

# pose_priors should cover essentially every imported image.
_MIN_PRIOR_COVERAGE = 0.9


def _require(module: str, hint: str):
    """Import a heavy optional dependency, turning ImportError into a message
    the user can act on instead of a traceback."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise StageError(f"{module} is not importable ({exc}). {hint}") from exc


_HLOC_HINT = ("Install it with 'pip install --no-deps -e .' inside the "
              "Hierarchical-Localization checkout")
_PYCOLMAP_HINT = ("Install a build matching the COLMAP binary, for example "
                  "pycolmap==3.12.6")


def params(cfg: dict) -> dict:
    return dict(cfg["database"])


def upstream(ws: Workspace) -> dict[str, str | None]:
    pf, gp, mt = ws.stage("preflight"), ws.stage("geopairs"), ws.stage("matching")
    return {
        "drone_profile": fingerprint(pf / "drone_profile.json"),
        "image_names": fingerprint(pf / "image_names.txt"),
        "pairs": fingerprint(gp / "pairs.txt"),
        "matching": fingerprint(mt / "matching_manifest.json"),
        "features": fingerprint(mt / _manifest_name(ws, "feature_file")),
        "matches": fingerprint(mt / _manifest_name(ws, "match_file")),
        "roma": fingerprint(mt / "roma_matches.h5"),
    }


def _manifest_name(ws: Workspace, key: str) -> str:
    """Look up an HDF5 file name recorded by the matching stage.

    The names embed the hloc configuration, so they cannot be hard-coded here.
    """
    path = ws.stage("matching") / "matching_manifest.json"
    if not path.is_file():
        return "__missing__"
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get(key) or "__missing__"
    except (OSError, json.JSONDecodeError):
        return "__missing__"


def _load_manifest(ws: Workspace) -> dict:
    path = ws.stage("matching") / "matching_manifest.json"
    if not path.is_file():
        raise StageError(f"missing {path}; run the matching stage first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# step 1 and 2 - create, import, patch the camera
# ---------------------------------------------------------------------------

def _create_and_import(ws: Workspace, image_names: list[str],
                       log: Log) -> tuple[Path, dict[str, int]]:
    pycolmap = _require("pycolmap", _PYCOLMAP_HINT)
    reconstruction = _require("hloc.reconstruction", _HLOC_HINT)

    db_path = ws.database_path()
    if db_path.exists():
        db_path.unlink()

    reconstruction.create_empty_db(db_path)
    with pycolmap.ostream():
        pycolmap.import_images(
            db_path, ws.images_dir, pycolmap.CameraMode.SINGLE,
            image_names=image_names,
            options=pycolmap.ImageReaderOptions(),
        )
    image_ids = reconstruction.get_image_ids(db_path)

    if not image_ids:
        raise StageError("no image was imported into the database")
    log.item("import", f"{len(image_ids)} images")
    return db_path, image_ids


def _write_camera(db_path: Path, profile: dict, n_images: int, log: Log) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        if profile["lock_intrinsics"]:
            values = profile["params"]
            blob = struct.pack("d" * len(values), *values)
            cur.execute(
                "UPDATE cameras SET model=?, params=?, prior_focal_length=1 "
                "WHERE camera_id=1",
                (profile["model_id"], blob),
            )
            conn.commit()
            log.item("camera", f"{profile['camera_model']} factory calibration "
                               f"written, intrinsics will be locked")
        else:
            log.item("camera", "EXIF estimate kept; bundle adjustment will "
                               "refine the intrinsics")

        cur.execute("SELECT COUNT(*) FROM pose_priors")
        n_prior = int(cur.fetchone()[0])
    finally:
        conn.close()

    log.item("priors", f"{n_prior} pose priors for {n_images} images")
    if n_prior < n_images * _MIN_PRIOR_COVERAGE:
        raise StageError(
            f"only {n_prior} pose priors for {n_images} images. COLMAP reads "
            f"them from EXIF GPS, so the EXIF tags are probably missing even "
            f"though the XMP ones are present"
        )
    return n_prior


# ---------------------------------------------------------------------------
# step 3 - verify and merge RoMa matches
# ---------------------------------------------------------------------------

def _verify_roma(roma_path: Path, sp_counts: dict[str, int], cfg_db: dict,
                 log: Log) -> tuple[dict, dict, int, int]:
    """Return (extra keypoints per image, pair index map, passed, dropped)."""
    import cv2
    import h5py

    min_inliers = cfg_db["roma_min_inliers"]
    min_ratio = cfg_db["roma_min_inlier_ratio"]
    keep_cap = cfg_db["roma_keep_cap"]
    rng = np.random.default_rng(_SUBSAMPLE_SEED)

    extra: dict[str, list[np.ndarray]] = {name: [] for name in sp_counts}
    pair_index: dict[tuple[str, str], tuple[int, int, int]] = {}
    n_pass = n_drop = 0

    with h5py.File(roma_path, "r") as hf:
        for a in hf:
            for b in hf[a]:
                if a not in extra or b not in extra:
                    n_drop += 1        # image no longer in the kept set
                    continue
                ka = hf[a][b]["keypoints0"][()].astype(np.float64)
                kb = hf[a][b]["keypoints1"][()].astype(np.float64)
                if len(ka) < min_inliers:
                    n_drop += 1
                    continue

                F, mask = cv2.findFundamentalMat(
                    ka, kb, cv2.USAC_MAGSAC, _MAGSAC_THRESHOLD_PX,
                    _MAGSAC_CONFIDENCE, _MAGSAC_MAX_ITERS)
                if F is None or mask is None:
                    n_drop += 1
                    continue
                inliers = mask.ravel().astype(bool)
                if inliers.sum() < min_inliers or inliers.mean() < min_ratio:
                    n_drop += 1
                    continue

                ka, kb = ka[inliers], kb[inliers]
                if len(ka) > keep_cap:
                    pick = rng.choice(len(ka), keep_cap, replace=False)
                    ka, kb = ka[pick], kb[pick]

                # The offset must be read before appending, because appending
                # changes it for the next pair touching the same image.
                off_a = sp_counts[a] + sum(len(x) for x in extra[a])
                off_b = sp_counts[b] + sum(len(x) for x in extra[b])
                extra[a].append(ka)
                extra[b].append(kb)
                pair_index[(a, b)] = (off_a, off_b, len(ka))
                n_pass += 1

    total = n_pass + n_drop
    if total:
        log.item("roma check", f"{n_pass} pairs accepted, {n_drop} dropped "
                               f"({n_drop / total:.0%} rejected as non-overlapping)")
    return extra, pair_index, n_pass, n_drop


# ---------------------------------------------------------------------------
# step 4 - write keypoints and matches
# ---------------------------------------------------------------------------

def _write_keypoints_and_matches(db_path: Path, ws: Workspace, log: Log,
                                 image_ids: dict[str, int], feature_path: Path,
                                 match_path: Path, extra: dict,
                                 pair_index: dict, pairs: list) -> int:
    pycolmap = _require("pycolmap", _PYCOLMAP_HINT)
    io_mod = _require("hloc.utils.io", _HLOC_HINT)
    get_keypoints, get_matches = io_mod.get_keypoints, io_mod.get_matches

    db = pycolmap.Database.open(str(db_path))
    try:
        for name, image_id in image_ids.items():
            kp = get_keypoints(feature_path, name)
            if extra.get(name):
                kp = np.vstack([kp] + extra[name])
            db.write_keypoints(
                image_id, (kp + _PIXEL_ORIGIN_SHIFT).astype(np.float64))

        written: set[tuple[int, int]] = set()
        for a, b in pairs:
            if a not in image_ids or b not in image_ids:
                continue
            id_a, id_b = image_ids[a], image_ids[b]
            if (id_a, id_b) in written or (id_b, id_a) in written:
                continue

            matches, _ = get_matches(match_path, a, b)   # N x 2 index pairs
            blocks = [matches] if len(matches) else []

            key = (a, b) if (a, b) in pair_index else (
                (b, a) if (b, a) in pair_index else None)
            if key is not None:
                off_a, off_b, count = pair_index[key]
                idx = np.arange(count)
                block = np.stack([idx + off_a, idx + off_b], 1)
                if key != (a, b):
                    block = block[:, ::-1]
                blocks.append(block)

            if not blocks:
                continue
            db.write_matches(id_a, id_b, np.vstack(blocks).astype(np.uint32))
            written.add((id_a, id_b))
    finally:
        db.close()

    log.item("matches", f"{len(written)} pairs written to the database")
    return len(written)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    triangulation = _require("hloc.triangulation", _HLOC_HINT)
    get_keypoints = _require("hloc.utils.io", _HLOC_HINT).get_keypoints

    cfg_db = cfg["database"]
    profile = load_profile(ws)
    image_names = load_image_names(ws)
    manifest = _load_manifest(ws)

    match_dir = ws.stage("matching")
    feature_path = match_dir / manifest["feature_file"]
    match_path = match_dir / manifest["match_file"]
    for path in (feature_path, match_path):
        if not path.is_file():
            raise StageError(f"missing {path}; run the matching stage first")

    pairs_file = ws.stage("geopairs") / "pairs.txt"
    pairs = [tuple(line.split()) for line in
             pairs_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    db_path, image_ids = _create_and_import(ws, image_names, log)
    n_prior = _write_camera(db_path, profile, len(image_ids), log)

    sp_counts = {name: len(get_keypoints(feature_path, name)) for name in image_ids}

    roma_path = match_dir / "roma_matches.h5"
    if cfg["matching"]["use_roma"] and roma_path.is_file():
        extra, pair_index, n_pass, n_drop = _verify_roma(
            roma_path, sp_counts, cfg_db, log)
    else:
        extra, pair_index, n_pass, n_drop = {}, {}, 0, 0
        log.item("roma check", "no RoMa matches to merge")

    n_written = _write_keypoints_and_matches(
        db_path, ws, log, image_ids, feature_path, match_path,
        extra, pair_index, pairs)

    log.info("geometric verification (RANSAC over every written pair)")
    triangulation.estimation_and_geometric_verification(
        db_path, pairs_file, verbose=False)

    n_verified = _count_verified(db_path)
    log.item("verified", f"{n_verified} two-view geometries survived")
    if n_verified == 0:
        raise StageError(
            "geometric verification left no valid pair; the matches are "
            "inconsistent and reconstruction cannot proceed"
        )

    return {
        "n_images": len(image_ids),
        "n_pose_priors": n_prior,
        "n_pairs_written": n_written,
        "n_verified_pairs": n_verified,
        "roma_accepted": n_pass,
        "roma_dropped": n_drop,
        "total_keypoints": int(sum(sp_counts.values())
                               + sum(len(x) for v in extra.values() for x in v)),
    }


def _count_verified(db_path: Path) -> int:
    conn = sqlite3.connect(str(db_path))
    try:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows > 0")
        return int(cur.fetchone()[0])
    finally:
        conn.close()


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__], "assemble the COLMAP database"))
