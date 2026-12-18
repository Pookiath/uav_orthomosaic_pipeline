"""
Feature extraction and matching - Phase 3.

Two steps:
  1. SuperPoint features and SuperGlue matching, both through hloc
  2. Dense refinement with RoMa on weakly matched pairs

Weak pairs are gated twice. They fall into two categories: pairs that really
overlap but have weak texture, which RoMa can rescue, and pairs that do not
overlap at all, where RoMa will happily invent a thousand mutually consistent
wrong matches and poison the view graph. The two are separated by requiring a
minimum number of SuperGlue matches and a GPS distance within the coverage
radius. In practice this removes more than 80 percent of the RoMa workload.

Both steps resume: hloc skips images and pairs already present in its HDF5
files, and the RoMa loop appends to its own file and skips finished pairs. A
job killed by its wall-clock limit can simply be resubmitted, which matters on
a shared cluster.

use_custom_corr must stay False. On Linux RoMa enables the fused-local-corr
CUDA kernel by default, but that wheel is ABI-locked to a specific torch build
and fails to load against torch 2.13 (undefined symbol: _ZN5torch...). On
Windows the sys_platform condition is false and RoMa falls back automatically,
which is why local development never exposes the problem.

Outputs:
  feats-<conf>.h5                  SuperPoint features
  <feats>_matches-<conf>_pairs.h5  SuperGlue matches
  roma_matches.h5                  RoMa refinement, absent when no weak pairs
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_image_names

NAME = "matching"
# The HDF5 names are derived from the hloc configuration at run time, so the
# completion check only asserts the pair list is present; run() verifies the
# feature and match files itself.
OUTPUTS = ["matching_manifest.json"]

# Progress is reported every this many pairs during the RoMa loop.
_REPORT_EVERY = 25


def params(cfg: dict) -> dict:
    p = dict(cfg["matching"])
    p["geopairs.overlap_margin"] = cfg["geopairs"]["overlap_margin"]
    return p


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "image_names": fingerprint(ws.stage("preflight") / "image_names.txt"),
        "pairs": fingerprint(ws.stage("geopairs") / "pairs.txt"),
        "anchor": fingerprint(ws.stage("geopairs") / "geo_anchor.json"),
    }


def _load_anchor(ws: Workspace) -> dict:
    path = ws.stage("geopairs") / "geo_anchor.json"
    if not path.is_file():
        raise StageError(f"missing {path}; run the geopairs stage first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_pairs(pairs_file: Path) -> list[tuple[str, str]]:
    out = []
    for line in pairs_file.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 2:
            out.append((parts[0], parts[1]))
    return out


# ---------------------------------------------------------------------------
# step 1 - SuperPoint and SuperGlue
# ---------------------------------------------------------------------------

def _extract_and_match(cfg: dict, ws: Workspace, log: Log,
                       image_names: list[str], pairs_file: Path) -> tuple[Path, Path]:
    try:
        from hloc import extract_features, match_features
    except ImportError as exc:
        raise StageError(
            f"hloc is not importable ({exc}). Install it with "
            f"'pip install --no-deps -e .' inside the Hierarchical-Localization "
            f"checkout"
        ) from exc

    out_dir = ws.stage(NAME)
    conf_name = cfg["matching"]["feature_conf"]
    matcher_name = cfg["matching"]["matcher_conf"]
    if conf_name not in extract_features.confs:
        raise StageError(f"unknown feature configuration: {conf_name}")
    if matcher_name not in match_features.confs:
        raise StageError(f"unknown matcher configuration: {matcher_name}")

    feature_conf = extract_features.confs[conf_name]
    matcher_conf = match_features.confs[matcher_name]

    log.info(f"extracting {conf_name} features for {len(image_names)} images")
    feature_path = extract_features.main(
        feature_conf, ws.images_dir, out_dir, image_list=image_names)

    log.info(f"matching with {matcher_name}")
    match_path = match_features.main(
        matcher_conf, pairs_file, feature_conf["output"], out_dir)

    return Path(feature_path), Path(match_path)


# ---------------------------------------------------------------------------
# step 2 - RoMa refinement
# ---------------------------------------------------------------------------

def _find_weak_pairs(match_path: Path, pairs: list[tuple[str, str]],
                     positions: dict[str, list[float]], cfg_m: dict,
                     radius: float, log: Log) -> list[tuple[str, str]]:
    import h5py

    weak: list[tuple[str, str]] = []
    skipped_no_match = skipped_far = 0
    dist_max = radius * cfg_m["roma_gps_dist_factor"]
    dist_max2 = dist_max ** 2
    min_matches = cfg_m["min_matches_for_refine"]
    min_gate = cfg_m["roma_min_matches"]

    with h5py.File(match_path, "r") as hf:
        for a, b in pairs:
            key = f"{a}/{b}" if f"{a}/{b}" in hf else (
                f"{b}/{a}" if f"{b}/{a}" in hf else None)
            n_valid = int((hf[key]["matches0"][()] > -1).sum()) if key else 0

            if n_valid >= min_matches:
                continue                    # already strong enough
            if n_valid < min_gate:
                skipped_no_match += 1       # gate 1: almost certainly no overlap
                continue
            pa, pb = positions.get(a), positions.get(b)
            if pa and pb and (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 > dist_max2:
                skipped_far += 1            # gate 2: too far apart on the ground
                continue
            weak.append((a, b))

    log.item("gating", f"{len(pairs)} candidates -> {len(weak)} for RoMa "
                       f"(excluded: {skipped_no_match} unmatched, "
                       f"{skipped_far} too far)")
    return weak


def _load_roma(cfg_m: dict, log: Log):
    import torch
    from romatch import roma_outdoor

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        log.warn("no CUDA device visible; RoMa on CPU is impractically slow")

    kwargs = {"device": device, "use_custom_corr": cfg_m["roma_use_custom_corr"]}
    if cfg_m["roma_fast"]:
        kwargs.update(coarse_res=420, upsample_res=560)
    log.detail(f"RoMa on {device}, "
               f"{'fast 420/560' if cfg_m['roma_fast'] else 'full 560/864'}, "
               f"custom_corr={kwargs['use_custom_corr']}")
    return roma_outdoor(**kwargs), device


def _refine_with_roma(cfg: dict, ws: Workspace, log: Log,
                      weak: list[tuple[str, str]], roma_path: Path) -> int:
    import cv2
    import h5py

    cfg_m = cfg["matching"]
    cap = cfg_m["roma_max_matches_per_pair"]
    model, device = _load_roma(cfg_m, log)

    written = 0
    with h5py.File(roma_path, "a") as out:
        done = {(a, b) for a in out for b in out[a]}
        todo = [p for p in weak if p not in done]
        log.info(f"RoMa: {len(done)} already done, {len(todo)} to compute")

        t0 = time.time()
        for i, (a, b) in enumerate(todo):
            pa, pb = str(ws.images_dir / a), str(ws.images_dir / b)
            im_a, im_b = cv2.imread(pa), cv2.imread(pb)
            if im_a is None or im_b is None:
                log.warn(f"unreadable image pair {a} / {b}, skipped")
                continue
            ha, wa = im_a.shape[:2]
            hb, wb = im_b.shape[:2]

            warp, certainty = model.match(pa, pb, device=device)
            matches, conf = model.sample(warp, certainty)
            ka, kb = model.to_pixel_coordinates(matches, ha, wa, hb, wb)
            ka = ka.cpu().numpy()
            kb = kb.cpu().numpy()
            conf = conf.cpu().numpy()

            if len(ka) > cap:
                keep = np.argsort(-conf)[:cap]
                ka, kb = ka[keep], kb[keep]

            group = out.create_group(f"{a}/{b}")
            group.create_dataset("keypoints0", data=ka.astype(np.float32))
            group.create_dataset("keypoints1", data=kb.astype(np.float32))
            written += 1

            if (i + 1) % _REPORT_EVERY == 0:
                rate = (time.time() - t0) / (i + 1)
                left = rate * (len(todo) - i - 1) / 60
                log.info(f"  {i + 1}/{len(todo)}  {rate:.1f}s/pair  "
                         f"~{left:.0f} min remaining")
    return written


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    cfg_m = cfg["matching"]
    out_dir = ws.stage(NAME)
    pairs_file = ws.stage("geopairs") / "pairs.txt"
    if not pairs_file.is_file():
        raise StageError(f"missing {pairs_file}; run the geopairs stage first")

    image_names = load_image_names(ws)
    pairs = _read_pairs(pairs_file)
    anchor = _load_anchor(ws)

    feature_path, match_path = _extract_and_match(
        cfg, ws, log, image_names, pairs_file)
    log.item("features", f"{feature_path.name} "
                         f"({feature_path.stat().st_size / 1024 ** 2:.0f} MB)")
    log.item("matches", f"{match_path.name} "
                        f"({match_path.stat().st_size / 1024 ** 2:.0f} MB)")

    roma_path = out_dir / "roma_matches.h5"
    n_weak = n_written = 0
    if cfg_m["use_roma"]:
        weak = _find_weak_pairs(match_path, pairs, anchor["positions"], cfg_m,
                                anchor["coverage_radius_m"], log)
        n_weak = len(weak)
        if weak:
            n_written = _refine_with_roma(cfg, ws, log, weak, roma_path)
            log.item("roma", f"{n_written} pairs refined "
                             f"({roma_path.stat().st_size / 1024 ** 2:.0f} MB)")
        else:
            log.item("roma", "no weak pair survived the gates")
    else:
        log.item("roma", "disabled")

    manifest = {
        "feature_file": feature_path.name,
        "match_file": match_path.name,
        "roma_file": roma_path.name if roma_path.exists() else None,
        "n_images": len(image_names),
        "n_pairs": len(pairs),
        "n_weak_pairs": n_weak,
    }
    (out_dir / "matching_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")

    return {
        "n_images": len(image_names),
        "n_pairs": len(pairs),
        "n_weak_pairs": n_weak,
        "n_roma_computed": n_written,
        "feature_file": feature_path.name,
        "match_file": match_path.name,
    }


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__],
                        "extract features and match image pairs"))
