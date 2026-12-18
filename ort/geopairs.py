"""
GPS-based candidate pairs - Phase 2.

Pre-filters image pairs by GPS position to avoid O(n^2) exhaustive matching.
Two photos are considered potentially overlapping when their ground coverage
circles intersect, that is when the centre distance is at most twice the
coverage radius. For 312 images the exhaustive set is 48516 pairs; the filter
usually leaves a few thousand.

The coverage radius comes from drone_profile.json written by preflight:
    ground_width    = altitude * image_width / focal_length_px
    coverage_radius = ground_width / 2 * overlap_margin

The projection origin is written separately to geo_anchor.json. It must stay
fixed: the similarity transform in the planes stage and any later
georeferencing are expressed relative to it, so recomputing with a different
origin would make two runs disagree.

Outputs:
  pairs.txt        one "imageA imageB" per line, consumed by hloc
  geo_anchor.json  origin, coverage radius and per-image plane coordinates
"""

from __future__ import annotations

import csv
import json
import math
from itertools import combinations
from pathlib import Path

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint

NAME = "geopairs"
OUTPUTS = ["pairs.txt", "geo_anchor.json"]

EARTH_RADIUS_M = 6378137.0
# Used when the camera has no calibrated focal length: a deliberately
# conservative guess of the ground width as a multiple of the altitude.
UNCALIBRATED_GROUND_WIDTH_FACTOR = 1.5


def params(cfg: dict) -> dict:
    p = dict(cfg["geopairs"])
    p["preflight.flight_alt_fallback_m"] = cfg["preflight"]["flight_alt_fallback_m"]
    return p


def upstream(ws: Workspace) -> dict[str, str | None]:
    pf = ws.stage("preflight")
    return {
        "drone_profile": fingerprint(pf / "drone_profile.json"),
        "image_names": fingerprint(pf / "image_names.txt"),
        "events": fingerprint(pf / "preflight_events.csv"),
    }


def load_profile(ws: Workspace) -> dict:
    path = ws.stage("preflight") / "drone_profile.json"
    if not path.is_file():
        raise StageError(f"missing {path}; run the preflight stage first")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def load_image_names(ws: Workspace) -> list[str]:
    path = ws.stage("preflight") / "image_names.txt"
    if not path.is_file():
        raise StageError(f"missing {path}; run the preflight stage first")
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def load_positions(ws: Workspace) -> list[dict]:
    """Read the kept events with a GPS fix from the preflight event table.

    The master file name is the key: preflight applies the filename filter when
    writing image_names.txt, and the master of a kept event is exactly the file
    handed to COLMAP.
    """
    path = ws.stage("preflight") / "preflight_events.csv"
    if not path.is_file():
        raise StageError(f"missing {path}; run the preflight stage first")

    rows = []
    with open(path, encoding="utf-8", newline="") as fh:
        for rec in csv.DictReader(fh):
            if rec.get("keep", "").strip().lower() not in ("true", "1"):
                continue
            try:
                lat, lon = float(rec["lat"]), float(rec["lon"])
            except (TypeError, ValueError):
                continue
            if lat != lat or lon != lon:
                continue
            rows.append({
                "filename": rec["master"],
                "lat": lat, "lon": lon,
                "alt": _maybe_float(rec.get("abs_alt")),
                "rel_alt": _maybe_float(rec.get("rel_alt")),
                "gps_status": rec.get("gps_status", ""),
                "rtk_flag": int(_maybe_float(rec.get("rtk_flag")) or 0),
            })
    if not rows:
        raise StageError("no kept event carries a GPS fix")
    return rows


def _maybe_float(value) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def make_projector(lat0: float, lon0: float):
    """Local equidistant plane, identical to the one used by preflight."""
    scale_lon = math.pi / 180 * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    scale_lat = math.pi / 180 * EARTH_RADIUS_M

    def to_xy(lat: float, lon: float) -> tuple[float, float]:
        return (lon - lon0) * scale_lon, (lat - lat0) * scale_lat

    return to_xy


def coverage_radius_m(profile: dict, cfg: dict) -> tuple[float, float, float]:
    """Return (altitude, ground width, coverage radius) in metres."""
    alt = profile.get("flight_altitude_m") or cfg["preflight"]["flight_alt_fallback_m"]
    focal_px = profile.get("focal_px")
    width_px = profile["image_size"][0]
    if focal_px:
        ground_width = alt * width_px / focal_px
    else:
        ground_width = alt * UNCALIBRATED_GROUND_WIDTH_FACTOR
    return alt, ground_width, ground_width / 2 * cfg["geopairs"]["overlap_margin"]


def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    out_dir = ws.stage(NAME)
    profile = load_profile(ws)
    wanted = set(load_image_names(ws))
    rows = [r for r in load_positions(ws) if r["filename"] in wanted]
    if not rows:
        raise StageError("no image in image_names.txt has a GPS fix")

    alt, ground_width, radius = coverage_radius_m(profile, cfg)
    log.item("geometry", f"altitude {alt:.1f} m, frame width {ground_width:.1f} m, "
                         f"candidate radius {radius:.1f} m")

    lat0, lon0 = rows[0]["lat"], rows[0]["lon"]
    to_xy = make_projector(lat0, lon0)
    positions = {r["filename"]: to_xy(r["lat"], r["lon"]) for r in rows}

    limit = (2 * radius) ** 2
    pairs = [
        (a, b)
        for (a, pa), (b, pb) in combinations(positions.items(), 2)
        if (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2 <= limit
    ]

    n = len(positions)
    exhaustive = n * (n - 1) // 2
    saved = 1 - len(pairs) / max(exhaustive, 1)
    log.item("pairs", f"{len(pairs)} of {exhaustive} exhaustive ({saved:.0%} saved) "
                      f"for {n} images")

    if len(pairs) <= n:
        raise StageError(
            f"only {len(pairs)} candidate pairs for {n} images; the overlap is "
            f"too small to reconstruct. Check the GPS coordinates and the "
            f"flight altitude, or raise geopairs.overlap_margin"
        )

    with open(out_dir / "pairs.txt", "w", encoding="utf-8") as fh:
        for a, b in pairs:
            fh.write(f"{a} {b}\n")

    anchor = {
        "lat0": lat0, "lon0": lon0,
        "earth_radius_m": EARTH_RADIUS_M,
        "flight_altitude_m": alt,
        "ground_width_m": ground_width,
        "coverage_radius_m": radius,
        "n_images": n,
        "positions": {name: [round(x, 4), round(y, 4)]
                      for name, (x, y) in positions.items()},
    }
    (out_dir / "geo_anchor.json").write_text(
        json.dumps(anchor, indent=2), encoding="utf-8")
    log.detail(f"origin lat0={lat0:.8f} lon0={lon0:.8f}")

    return {
        "n_images": n,
        "n_pairs": len(pairs),
        "n_exhaustive": exhaustive,
        "saved_frac": round(saved, 4),
        "coverage_radius_m": round(radius, 3),
        "lat0": lat0, "lon0": lon0,
    }


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__], "build GPS candidate pairs"))
