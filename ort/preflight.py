"""
Preflight checks - Phase 1.

Reads XMP and EXIF from image headers, groups files into capture events (one
shutter release produces several files), and runs three layers of checks before
emitting the image list and camera profile used by the rest of the pipeline.

  Gate     Batch level. Camera consistency, GPS coverage, grouping integrity.
           A failure here means the batch itself is unusable; dropping
           individual photos cannot fix it.
  Filter   Event level. Produces the blacklist: off-nadir, missing attitude
           reading, motion blur, missing RGB master.
  Advisor  Computed on the surviving set: connectivity, overlap, coverage gaps.
           Order matters - the connectivity graph of 605 photos is not the
           connectivity graph of 628.

Differences from the notebook version:
  1. All display cells removed; only computation and a compact summary remain
  2. The motion blur limit is a physical displacement (max_blur_m) instead of a
     pixel count derived from the output GSD, so changing the output resolution
     no longer changes the blacklist and stages 1-8 stay reusable
  3. The canvas size check moved to the compose module, which is what actually
     depends on the GSD
  4. prior_std is only derived here; the override is applied by the mapper
  5. Runtime strings and column names are English

Outputs:
  preflight_files.csv     one row per scanned file
  preflight_events.csv    one row per capture event, with every rule flag
  preflight_report.json   audit report
  preflight_dropped.txt   paths of rejected files
  drone_profile.json      camera profile, consumed by six downstream modules
  image_names.txt         file names handed to COLMAP
"""

from __future__ import annotations

import re
import json
import math
import time
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import cv2
from PIL import Image

from .cli import Log, FatalCheck, StageError, standalone
from .paths import Workspace

NAME = "preflight"
OUTPUTS = [
    "preflight_events.csv",
    "preflight_files.csv",
    "preflight_report.json",
    "preflight_dropped.txt",
    "drone_profile.json",
    "image_names.txt",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
EARTH_RADIUS_M = 6378137.0
GPS_INFO_TAG = 34853
EXIF_IFD_TAG = 0x8769

_XMP_OPEN, _XMP_CLOSE = b"<x:xmpmeta", b"</x:xmpmeta>"
_RE_ATTR = re.compile(rb'([\w\-]+:[\w\-]+)\s*=\s*"([^"]*)"')
_RE_ELEM = re.compile(rb"<([\w\-]+:[\w\-]+)>([^<]*)</")
# DJI file name: DJI_<14 digit timestamp>_<3..6 digit index>
_RE_KEY = re.compile(r"^(DJI_(\d{14})_(\d{3,6}))[._]")


# ---------------------------------------------------------------------------
# stage protocol
# ---------------------------------------------------------------------------

def params(cfg: dict) -> dict:
    """Parameters this stage reads. overlap_margin lives in the geopairs
    section but is used here for the connectivity radius, so it is pulled in
    explicitly rather than duplicated in the configuration file."""
    p = dict(cfg["preflight"])
    p["geopairs.overlap_margin"] = cfg["geopairs"]["overlap_margin"]
    return p


def upstream(ws: Workspace) -> dict[str, str | None]:
    """The image directory is the only input. Hashing every file would cost a
    full read of the dataset, so the file count and total size are used."""
    total = count = 0
    for entry in ws.images_dir.rglob("*"):
        if entry.is_file() and entry.suffix.lower() in IMAGE_EXTS:
            total += entry.stat().st_size
            count += 1
    return {"images": f"{count}:{total}"}


# ---------------------------------------------------------------------------
# header reading
# ---------------------------------------------------------------------------

def _find_xmp(raw: bytes) -> bytes | None:
    start = raw.find(_XMP_OPEN)
    if start == -1:
        return None
    end = raw.find(_XMP_CLOSE, start)
    return raw[start:end] if end != -1 else None


def _capture_key(path: Path) -> str:
    """Map a file to its capture event: (parent directory, sequence number).

    Deliberately excludes the timestamp. On the Mavic 3M the RGB and
    multispectral exposures are tens of milliseconds apart, so across a second
    boundary the 14-digit timestamp in the file name differs by one. Including
    it would split a single shutter release into two events, and the
    multispectral half would have no RGB master - the code would then read the
    serial number, image size and calibration of the multispectral camera and
    poison the camera profile. The parent directory stays in the key so that
    identical sequence numbers from different sorties are not merged.
    """
    m = _RE_KEY.match(path.name)
    return f"{path.parent}|{m.group(3)}" if m else f"{path.parent}|{path.stem}"


def _capture_ts(path: Path) -> datetime | None:
    """Timestamp from the file name, used only for sequence conflict detection."""
    m = _RE_KEY.match(path.name)
    if m:
        try:
            return datetime.strptime(m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    return None


def _read_xmp(path: Path, header_bytes: int) -> dict[str, str]:
    """Regex over raw bytes; the XML is never parsed."""
    try:
        with path.open("rb") as fh:
            block = _find_xmp(fh.read(header_bytes))
        if block is None:
            block = _find_xmp(path.read_bytes())     # not in the header, rare
        if block is None:
            return {}
    except OSError:
        return {}
    out: dict[str, str] = {}
    for m in _RE_ATTR.finditer(block):
        key = m.group(1).decode()
        if not key.startswith("xmlns:"):
            out[key] = m.group(2).decode("utf-8", "ignore")
    for m in _RE_ELEM.finditer(block):
        out.setdefault(m.group(1).decode(), m.group(2).decode("utf-8", "ignore"))
    return out


def _read_exif(path: Path) -> dict:
    """Only the fields the checks need, plus image size. Pixels are not decoded."""
    try:
        with Image.open(path) as im:
            w, h = im.size
            exif = im.getexif()
            ifd = exif.get_ifd(EXIF_IFD_TAG)
            return {
                "w": w, "h": h,
                "exif_gps": GPS_INFO_TAG in exif,
                "exposure_s": float(ifd[33434]) if ifd.get(33434) else None,
                "fnumber":    float(ifd[33437]) if ifd.get(33437) else None,
                "iso":        float(ifd[34855]) if ifd.get(34855) else None,
                "focal_mm":   float(ifd[37386]) if ifd.get(37386) else None,
            }
    except Exception:
        return {"w": None, "h": None, "exif_gps": False, "exposure_s": None,
                "fnumber": None, "iso": None, "focal_mm": None}


def _pick_master(files: list[Path]) -> Path:
    """One representative file per event: prefer _D.JPG, then any JPG, then TIF."""
    for f in files:
        if f.name.upper().endswith("_D.JPG"):
            return f
    for f in files:
        if f.suffix.upper() in (".JPG", ".JPEG"):
            return f
    return sorted(files)[0]


def _fnum(d: dict, key: str) -> float:
    value = d.get(key)
    if value is None:
        return np.nan
    try:
        return float(str(value).replace("+", "").strip())
    except ValueError:
        return np.nan


# ---------------------------------------------------------------------------
# scanning and the event table
# ---------------------------------------------------------------------------

def _scan(images_dir: Path, cfg_pf: dict, log: Log) -> dict:
    all_files = sorted(p for p in images_dir.rglob("*")
                       if p.suffix.lower() in IMAGE_EXTS)
    if not all_files:
        raise StageError(f"no image files under {images_dir}")

    groups: dict[str, list[Path]] = {}
    for path in all_files:
        groups.setdefault(_capture_key(path), []).append(path)
    masters = {k: _pick_master(v) for k, v in groups.items()}
    keys = list(masters)

    # Files inside one event should share a timestamp to within a second. A
    # larger spread means the sequence numbers are duplicated across tasks.
    conflicts = []
    for key, files in groups.items():
        stamps = [t for t in (_capture_ts(f) for f in files) if t is not None]
        if stamps:
            spread = (max(stamps) - min(stamps)).total_seconds()
            if spread > cfg_pf["seq_conflict_s"]:
                conflicts.append({"event": key.split("|")[-1],
                                  "n_files": len(files),
                                  "spread_s": spread})

    t0 = time.perf_counter()
    header_bytes = cfg_pf["header_bytes"]
    with ThreadPoolExecutor(max_workers=cfg_pf["scan_workers"]) as pool:
        xmps = dict(zip(keys, pool.map(
            lambda k: _read_xmp(masters[k], header_bytes), keys)))
        exifs = dict(zip(keys, pool.map(
            lambda k: _read_exif(masters[k]), keys)))
    scan_secs = time.perf_counter() - t0

    log.item("scan", f"{len(all_files)} files / {len(groups)} events   "
                     f"{scan_secs:.1f}s")
    log.detail(f"empty XMP: {sum(1 for v in xmps.values() if not v)}")
    log.detail(f"non-RGB masters: "
               f"{sum(1 for m in masters.values() if not m.name.upper().endswith('_D.JPG'))}")

    return {"all_files": all_files, "groups": groups, "masters": masters,
            "xmps": xmps, "exifs": exifs, "conflicts": conflicts,
            "scan_secs": scan_secs}


def _build_events(scan: dict, images_dir: Path) -> tuple[pd.DataFrame, str | None]:
    xmps, groups, masters, exifs = (scan["xmps"], scan["groups"],
                                    scan["masters"], scan["exifs"])

    # Pick one time source covering the whole batch, so local time and UTC are
    # never mixed inside a single dataset.
    def coverage(field: str) -> int:
        return sum(1 for v in xmps.values() if v.get(field))

    time_field = None
    for candidate in ("drone-dji:UTCAtExposure", "xmp:CreateDate"):
        if coverage(candidate) == len(xmps):
            time_field = candidate
            break

    def parse_time(x: dict, path: Path) -> datetime | None:
        if time_field:
            raw = x.get(time_field, "")
            for fmt, n in (("%Y-%m-%dT%H:%M:%S.%f", 26), ("%Y-%m-%dT%H:%M:%S", 19)):
                try:
                    return datetime.strptime(raw[:n], fmt)
                except ValueError:
                    continue
        m = _RE_KEY.match(path.name)                # fall back to the file name
        if m:
            try:
                return datetime.strptime(m.group(2), "%Y%m%d%H%M%S")
            except ValueError:
                pass
        return None

    rows = []
    for key, files in groups.items():
        x, e, master = xmps[key], exifs[key], masters[key]
        m = _RE_KEY.match(master.name)
        upper = [f.name.upper() for f in files]
        rows.append({
            "event": m.group(1) if m else key.split("|")[-1],
            "seq": key.split("|")[-1],
            "folder": (str(master.parent.relative_to(images_dir))
                       if master.parent != images_dir else "."),
            "master": master.name,
            "n_files": len(files),
            "master_is_rgb": master.name.upper().endswith("_D.JPG"),
            "n_rgb": sum(1 for n in upper if n.endswith("_D.JPG")),
            "n_ms": sum(1 for n in upper if "_MS_" in n),
            "ms_bands": ",".join(sorted(n.split("_MS_")[-1].split(".")[0]
                                        for n in upper if "_MS_" in n)),
            "datetime": parse_time(x, master),
            # position, primary source is XMP
            "lat": _fnum(x, "drone-dji:GpsLatitude"),
            "lon": _fnum(x, "drone-dji:GpsLongitude"),
            "abs_alt": _fnum(x, "drone-dji:AbsoluteAltitude"),
            "rel_alt": _fnum(x, "drone-dji:RelativeAltitude"),
            # attitude
            "gimbal_pitch": _fnum(x, "drone-dji:GimbalPitchDegree"),
            "gimbal_roll": _fnum(x, "drone-dji:GimbalRollDegree"),
            "gimbal_yaw": _fnum(x, "drone-dji:GimbalYawDegree"),
            "flight_yaw": _fnum(x, "drone-dji:FlightYawDegree"),
            # positioning quality
            "gps_status": x.get("drone-dji:GpsStatus", ""),
            "rtk_flag": _fnum(x, "drone-dji:RtkFlag"),
            "rtk_diff_age": _fnum(x, "drone-dji:RtkDiffAge"),
            "rtk_std_lat": _fnum(x, "drone-dji:RtkStdLat"),
            "rtk_std_lon": _fnum(x, "drone-dji:RtkStdLon"),
            "rtk_std_hgt": _fnum(x, "drone-dji:RtkStdHgt"),
            "alt_type": x.get("drone-dji:AltitudeType", ""),
            "surveying": _fnum(x, "drone-dji:SurveyingMode"),
            # camera calibration
            "dewarp_flag": x.get("drone-dji:DewarpFlag", ""),
            "dewarp_data": x.get("drone-dji:DewarpData", ""),
            "cal_focal": _fnum(x, "drone-dji:CalibratedFocalLength"),
            "cal_cx": _fnum(x, "drone-dji:CalibratedOpticalCenterX"),
            "cal_cy": _fnum(x, "drone-dji:CalibratedOpticalCenterY"),
            "cam_sn": x.get("drone-dji:CameraSerialNumber", ""),
            "drone_model": (x.get("drone-dji:DroneModel", "")
                            or x.get("tiff:Model", "")),
            "capture_uuid": x.get("drone-dji:CaptureUUID", ""),
            # EXIF
            "w_img": e["w"], "h_img": e["h"], "exif_gps": e["exif_gps"],
            "exposure_s": e["exposure_s"], "fnumber": e["fnumber"],
            "iso": e["iso"], "focal_mm": e["focal_mm"],
            "_key": key,
        })

    ev = (pd.DataFrame(rows)
          .sort_values(["datetime", "event"], kind="stable")
          .reset_index(drop=True))
    return ev, time_field


def _add_derived(ev: pd.DataFrame, sortie_gap_s: float) -> tuple[float, float]:
    """Local equidistant plane plus per-event motion. Origin is the first event
    with a GPS fix, matching the projection used by the geopairs stage."""
    lat0 = float(ev["lat"].dropna().iloc[0])
    lon0 = float(ev["lon"].dropna().iloc[0])

    ev["x_m"] = ((ev["lon"] - lon0) * math.pi / 180
                 * EARTH_RADIUS_M * math.cos(math.radians(lat0)))
    ev["y_m"] = (ev["lat"] - lat0) * math.pi / 180 * EARTH_RADIUS_M
    ev["dt_s"] = ev["datetime"].diff().dt.total_seconds()
    ev["step_m"] = np.hypot(ev["x_m"].diff(), ev["y_m"].diff())
    ev["speed_ms"] = ev["step_m"] / ev["dt_s"]
    ev["course_deg"] = (np.degrees(np.arctan2(ev["x_m"].diff(),
                                              ev["y_m"].diff())) + 360) % 360

    # A new sortie starts at a time break or a change of directory.
    new = (ev["dt_s"].isna() | (ev["dt_s"] > sortie_gap_s)
           | (ev["folder"] != ev["folder"].shift()))
    ev["sortie"] = new.cumsum()
    ev.loc[new, ["dt_s", "step_m", "speed_ms", "course_deg"]] = np.nan
    return lat0, lon0


# ---------------------------------------------------------------------------
# layer 1 - gate
# ---------------------------------------------------------------------------

def _run_gate(ev: pd.DataFrame, scan: dict, cfg_pf: dict) -> tuple[pd.DataFrame, bool, float]:
    checks: list[dict] = []

    def add(rid: str, rule: str, ok: bool, detail: str, severity: str = "fatal") -> None:
        checks.append({"id": rid, "rule": rule,
                       "result": "pass" if ok else "fail",
                       "severity": severity, "observed": detail})

    # Camera consistency is judged only on events whose master is an _D.JPG.
    # The multispectral head is a different camera; its serial number, image
    # size and calibration legitimately differ and must not break uniqueness.
    rgb_ev = ev[ev["master_is_rgb"]]
    if rgb_ev.empty:
        raise StageError("no event has an _D.JPG master; check the file naming")

    def uniq(col: str) -> list:
        return list(rgb_ev[col].replace("", np.nan).dropna().unique())

    # G1/G2/G4/G7 uniqueness: prerequisites for locking intrinsics and for a
    # single altitude datum.
    for rid, col, rule in (("G1", "cam_sn", "camera serial number is unique"),
                           ("G2", "drone_model", "drone model is unique"),
                           ("G4", "dewarp_data", "calibration data is unique"),
                           ("G7", "alt_type", "altitude datum is unique")):
        u = uniq(col)
        detail = (f"1 value: {str(u[0])[:60]}" if len(u) == 1
                  else f"{len(u)} values: {[str(s)[:24] for s in u[:3]]}")
        add(rid, rule, len(u) == 1, detail)

    # G3 image size uniqueness: the undistortion maps are computed once and
    # shared by every image.
    sizes = rgb_ev[["w_img", "h_img"]].dropna().drop_duplicates()
    add("G3", "image size is unique", len(sizes) == 1,
        f"{len(sizes)}: {[f'{int(r.w_img)}x{int(r.h_img)}' for r in sizes.itertuples()][:3]}")

    # G5 DewarpFlag 1 means the camera already removed distortion; applying the
    # coefficients again over-corrects without raising any error.
    flags = uniq("dewarp_flag")
    add("G5", "DewarpFlag is unique and zero", flags == ["0"],
        f"values {flags or 'missing'}")

    # G6 GPS coverage
    n_xmp = int(ev[["lat", "lon"]].notna().all(axis=1).sum())
    n_exif = int(ev["exif_gps"].sum())
    add("G6", f"GPS coverage >= {cfg_pf['gps_coverage_min']:.0%}",
        min(n_xmp, n_exif) >= len(ev) * cfg_pf["gps_coverage_min"],
        f"XMP {n_xmp}/{len(ev)}, EXIF {n_exif}/{len(ev)} "
        f"(EXIF feeds COLMAP pose priors)")

    # G8 calibration route: a branch, not a rejection
    has_dewarp = len(uniq("dewarp_data")) == 1
    add("G8", "calibration route", True,
        "DewarpData present -> OPENCV with locked intrinsics" if has_dewarp
        else "no DewarpData -> SIMPLE_RADIAL with intrinsics refined by BA "
             "(degraded accuracy)",
        "branch")

    # G9 grouping integrity. Fatal rather than a warning: if the grouping is
    # wrong, nothing downstream can be trusted. Missing files are not judged
    # here - a missing RGB master is handled by F6, missing multispectral by G12.
    n_files_hist = ev["n_files"].value_counts().to_dict()
    dup_uuid = int(ev["capture_uuid"].replace("", np.nan).dropna().duplicated().sum())
    add("G9", "grouping is structurally correct",
        len(scan["conflicts"]) == 0 and dup_uuid == 0,
        f"{len(ev)} events; sequence conflicts {len(scan['conflicts'])}; "
        f"duplicate UUIDs {dup_uuid}")

    # G12 per-event completeness, warning only
    expected = cfg_pf["files_per_event"] or int(ev["n_files"].mode()[0])
    no_rgb = ev[ev["n_rgb"] == 0]
    ms_short = ev[(ev["n_rgb"] > 0) & (ev["n_ms"] < expected - 1)]
    dup_rgb = ev[ev["n_rgb"] > 1]
    add("G12", "each event is complete",
        len(no_rgb) == 0 and len(ms_short) == 0 and len(dup_rgb) == 0,
        f"expected {expected} files/event, observed {n_files_hist}; "
        f"missing RGB {len(no_rgb)} (dropped by F6); "
        f"incomplete multispectral {len(ms_short)} (does not affect RGB mosaic); "
        f"duplicate RGB {len(dup_rgb)}",
        "warning")

    # G11 multispectral head, recorded only
    ms_master = ev[~ev["master_is_rgb"]]
    add("G11", "multispectral head (informational)", True,
        f"{len(ms_master)} events represented by a non-RGB file" if len(ms_master)
        else "every event is represented by an _D.JPG",
        "branch")

    # G10 focal length cross-check: the fx inside DewarpData should agree with
    # CalibratedFocalLength.
    if has_dewarp:
        fx_px = float(uniq("dewarp_data")[0].split(";")[-1].split(",")[0])
        cal = (float(rgb_ev["cal_focal"].median())
               if rgb_ev["cal_focal"].notna().any() else np.nan)
        rel = abs(fx_px - cal) / cal if cal == cal else np.nan
        add("G10", "focal length cross-check",
            (rel < 0.02) if rel == rel else True,
            f"DewarpData fx={fx_px:.2f}, CalibratedFocalLength={cal:.2f}, "
            f"difference {rel:.2%}", "warning")
    else:
        fx_px = np.nan
        add("G10", "focal length cross-check", True, "no DewarpData, skipped",
            "warning")

    return pd.DataFrame(checks), has_dewarp, fx_px


# ---------------------------------------------------------------------------
# layer 2 - filter
# ---------------------------------------------------------------------------

def _run_filter(ev: pd.DataFrame, cfg_pf: dict, fx_px: float) -> tuple[pd.DataFrame, dict]:
    alt_med = (float(ev["rel_alt"].median()) if ev["rel_alt"].notna().any()
               else cfg_pf["flight_alt_fallback_m"])

    # Image size must come from RGB masters and must be the mode: an event
    # missing its _D.JPG carries the multispectral sensor's dimensions.
    rgb_sizes = ev.loc[ev["master_is_rgb"], ["w_img", "h_img"]].dropna()
    if rgb_sizes.empty:
        raise StageError("no event carries an RGB master; cannot determine image size")
    w_img = int(rgb_sizes["w_img"].mode()[0])
    h_img = int(rgb_sizes["h_img"].mode()[0])
    gsd_native_m = alt_med / fx_px if fx_px == fx_px else np.nan

    # F1 near-nadir, expressed as the zenith angle of the optical axis.
    #
    #   With the aeronautical convention R = Rz(yaw) Ry(pitch) Rx(roll) and the
    #   optical axis along +x in the body frame:
    #     Rx(roll) [1,0,0]T = [1,0,0]T        roll about x leaves x unchanged
    #     Ry(pitch)[1,0,0]T = [cos p, 0, -sin p]T
    #     Rz(yaw) does not change the z component
    #   so the zenith angle is |pitch + 90| and is independent of roll and yaw.
    #
    #   Pitch alone is therefore sufficient. An earlier roll-based rule was
    #   wrong: at pitch = -90 the gimbal is at a gimbal-lock singularity, where
    #   (roll=0, yaw=t) and (roll=180, yaw=t+-180) describe the same physical
    #   attitude. DJI writes the second form on reverse flight lines, and those
    #   photos point straight down just like the roll=0 ones.
    ev["zenith_deg"] = (ev["gimbal_pitch"] + 90).abs().round(3)
    lo, hi = -90 - cfg_pf["nadir_tol_deg"], -90 + cfg_pf["nadir_tol_deg"]
    ev["drop_F1_off_nadir"] = ev["zenith_deg"] > cfg_pf["nadir_tol_deg"]

    # F3 no pitch reading: cannot be judged, dropped conservatively
    ev["drop_F3_no_attitude"] = ev["gimbal_pitch"].isna()

    # F6 no RGB master: the event cannot contribute to an RGB mosaic. Whether
    # the loss matters is decided by A9, not by a hard stop here.
    ev["drop_F6_no_rgb"] = ev["n_rgb"] == 0

    # F4 motion blur as a physical displacement, independent of the output GSD.
    ev["blur_m"] = ev["speed_ms"] * ev["exposure_s"]
    ev["drop_F4_blurred"] = ev["blur_m"] > cfg_pf["max_blur_m"]

    # F5 altitude outlier: an empirical rule that proved useless on two batches
    # (the return leg flies at the survey altitude), so it warns and drops nothing.
    alt_dev = (ev["rel_alt"] - alt_med).abs()
    ev["warn_F5_altitude"] = alt_dev > max(0.10 * alt_med, 1.0)

    drop_cols = [c for c in ev.columns if c.startswith("drop_F")]
    ev["drop"] = ev[drop_cols].any(axis=1)

    # Attitude rejections and completeness rejections are counted separately:
    #   F1/F3/F4 are attitude problems - a high rate means this batch is not a
    #            nadir mapping mission at all (F-a)
    #   F6 is a missing file - the rate alone says nothing, the consequence
    #      depends entirely on whether the ground coverage opens a hole (A9)
    pose_cols = [c for c in drop_cols if c != "drop_F6_no_rgb"]
    pose_drop_frac = float(ev[pose_cols].any(axis=1).mean())
    norgb_frac = float(ev["drop_F6_no_rgb"].mean())

    # Margin from every observation to the decision boundary: a leading indicator.
    pitch = ev["gimbal_pitch"].dropna()
    margin_pitch = (float(np.minimum((pitch - lo).abs(), (pitch - hi).abs()).min())
                    if len(pitch) else 0.0)
    drop_frac = float(ev["drop"].mean())
    n_keep = int(len(ev) - ev["drop"].sum())

    checks = [
        ("F-a", f"attitude rejections <= {cfg_pf['max_drop_frac']:.0%}",
         pose_drop_frac <= cfg_pf["max_drop_frac"],
         f"F1+F3+F4 dropped {int(ev[pose_cols].any(axis=1).sum())}/{len(ev)} = "
         f"{pose_drop_frac:.1%} (exceeding this suggests an oblique mission)",
         "fatal"),
        ("F-e", "missing RGB rate", norgb_frac == 0,
         f"F6 dropped {int(ev['drop_F6_no_rgb'].sum())}/{len(ev)} = {norgb_frac:.1%} "
         f"(harmful only if A9 reports coverage holes)", "warning"),
        ("F-b", f"pitch margin >= {cfg_pf['min_margin_deg']} deg",
         margin_pitch >= cfg_pf["min_margin_deg"],
         f"{margin_pitch:.1f} deg (both measured batches: 15.0)", "fatal"),
        ("F-c", f"kept events >= {cfg_pf['min_keep_captures']}",
         n_keep >= cfg_pf["min_keep_captures"], f"{n_keep}", "fatal"),
    ]
    df = pd.DataFrame(checks, columns=["id", "rule", "_ok", "observed", "severity"])
    df["result"] = np.where(df["_ok"], "pass", "fail")
    df = df[["id", "rule", "result", "severity", "observed"]]

    stats = {"alt_med": alt_med, "w_img": w_img, "h_img": h_img,
             "gsd_native_m": gsd_native_m, "margin_pitch": margin_pitch,
             "drop_frac": drop_frac, "pose_drop_frac": pose_drop_frac,
             "norgb_frac": norgb_frac}
    return df, stats


# ---------------------------------------------------------------------------
# layer 3 - advisor
# ---------------------------------------------------------------------------

def _run_advisor(ev: pd.DataFrame, cfg: dict, stats: dict,
                 fx_px: float) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg_pf = cfg["preflight"]
    # Order matters: the connectivity graph of the surviving photos is not the
    # connectivity graph of the full set.
    kp = ev[~ev["drop"]].reset_index(drop=True)
    alt_med, w_img, h_img = stats["alt_med"], stats["w_img"], stats["h_img"]

    if fx_px == fx_px:
        ground_w = alt_med * w_img / fx_px       # ground width of one frame, m
        ground_h = alt_med * h_img / fx_px
    else:
        ground_w = ground_h = alt_med * 1.5      # conservative guess when degraded
    cov_r = ground_w / 2 * cfg["geopairs"]["overlap_margin"]

    P = kp[["x_m", "y_m"]].to_numpy(float)

    # A1 connectivity of the surviving track, with the candidate pair count as
    # a by-product. Union-find over the coverage radius.
    parent = list(range(len(P)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    d2, n_pairs = (2 * cov_r) ** 2, 0
    for i in range(len(P)):
        dd = ((P[i + 1:] - P[i]) ** 2).sum(1)
        for j in np.where(dd <= d2)[0]:
            n_pairs += 1
            a, b = find(i), find(int(i + 1 + j))
            if a != b:
                parent[a] = b
    components: dict[int, list[int]] = {}
    for i in range(len(P)):
        components.setdefault(find(i), []).append(i)
    comp_sizes = sorted((len(v) for v in components.values()), reverse=True)

    # A2 overlap
    fwd_step = float(kp["step_m"].median())
    fwd_ov = 1 - fwd_step / ground_h
    gaps = []
    for i in range(len(P)):
        # Sideways: ignore the +-5 temporally adjacent frames and find the
        # nearest photo on another flight line.
        far = np.abs(np.arange(len(P)) - i) > 5
        if far.any():
            gaps.append(float(np.sqrt(((P[far] - P[i]) ** 2).sum(1)).min()))
    side_step = float(np.median(gaps)) if gaps else np.nan
    side_ov = 1 - side_step / ground_w

    # A4 positioning quality -> prior standard deviations. Only the automatic
    # value is derived here; the override is applied by the mapping stage.
    status = kp["gps_status"].value_counts(normalize=True).to_dict()
    is_rtk = status.get("RTK", 0) > 0.8
    rtk_fixed = is_rtk and float(kp["rtk_flag"].median()) >= 50
    if rtk_fixed:
        prior_std, pos_quality = (0.3, 0.3, 0.3), "RTK fixed"
    elif is_rtk:
        prior_std, pos_quality = (0.5, 0.5, 0.5), "RTK float"
    else:
        prior_std, pos_quality = (2.0, 2.0, 3.0), "standard GPS"

    # Survey extent. The canvas size check lives in the compose stage because
    # only that stage knows the output resolution.
    span_x = float(P[:, 0].max() - P[:, 0].min()) + ground_w
    span_y = float(P[:, 1].max() - P[:, 1].min()) + ground_h

    # A9 ground coverage holes. Each photo is counted over its inscribed circle,
    # a rotation-invariant and conservative estimate. The core area is the
    # survey area eroded by one coverage radius, which removes the naturally
    # thin coverage along the survey boundary.
    r_in = min(ground_w, ground_h) / 2.0
    gs = cfg_pf["cover_grid_m"]
    x0, y0 = P[:, 0].min() - ground_w, P[:, 1].min() - ground_h
    nx = int((P[:, 0].max() + ground_w - x0) / gs) + 1
    ny = int((P[:, 1].max() + ground_h - y0) / gs) + 1
    GX, GY = np.meshgrid(x0 + (np.arange(nx) + .5) * gs,
                         y0 + (np.arange(ny) + .5) * gs)
    cover_map = np.zeros((ny, nx), np.int32)
    for px, py in P:
        cover_map += ((GX - px) ** 2 + (GY - py) ** 2 <= r_in ** 2)

    seen = (cover_map >= 1).astype(np.uint8)
    kernel = int(2 * r_in / gs) | 1
    closed = cv2.morphologyEx(seen, cv2.MORPH_CLOSE,
                              np.ones((kernel, kernel), np.uint8))
    filled = closed.copy()
    cv2.floodFill(filled, np.zeros((ny + 2, nx + 2), np.uint8), (0, 0), 1)
    survey_mask = closed.astype(bool) | (filled == 0)
    core_mask = cv2.erode(survey_mask.astype(np.uint8), np.ones((3, 3), np.uint8),
                          iterations=max(1, int(r_in / gs))).astype(bool)
    hole_mask = core_mask & (cover_map < cfg_pf["min_cover"])
    n_lab, _, hstat, _ = cv2.connectedComponentsWithStats(
        hole_mask.astype(np.uint8), 8)
    cell = gs * gs
    hole_areas = sorted((hstat[i, cv2.CC_STAT_AREA] * cell
                         for i in range(1, n_lab)), reverse=True)
    core_m2 = core_mask.sum() * cell
    hole_m2 = sum(hole_areas)
    hole_frac = hole_m2 / core_m2 if core_m2 else 0.0
    cover_med = int(np.median(cover_map[core_mask])) if core_mask.any() else 0

    checks = [
        ("A9", f"no ground coverage holes (<{cfg_pf['max_hole_frac']:.0%})",
         hole_frac <= cfg_pf["max_hole_frac"],
         f"core {core_m2:.0f} m2, median {cover_med} views; "
         f"{len(hole_areas)} holes totalling {hole_m2:.0f} m2 = {hole_frac:.2%}, "
         f"largest {hole_areas[0] if hole_areas else 0:.0f} m2", "fatal"),
        ("A1", "surviving track is a single component", len(comp_sizes) == 1,
         f"{len(comp_sizes)} components, sizes {comp_sizes[:5]}", "fatal"),
        ("A2a", f"forward overlap >= {cfg_pf['min_fwd_overlap']:.0%}",
         fwd_ov >= cfg_pf["min_fwd_overlap"],
         f"{fwd_ov:.1%} (spacing {fwd_step:.2f} m / frame height {ground_h:.1f} m)",
         "fatal"),
        ("A2b", f"side overlap >= {cfg_pf['min_side_overlap']:.0%}",
         side_ov >= cfg_pf["min_side_overlap"],
         f"{side_ov:.1%} (line spacing {side_step:.2f} m / frame width "
         f"{ground_w:.1f} m, estimated)", "fatal"),
        ("A3", "candidate pairs exceed event count", n_pairs > len(kp),
         f"{n_pairs} pairs vs {len(kp)} events", "fatal"),
        ("A4", "positioning quality is RTK fixed", bool(rtk_fixed),
         f"{pos_quality} -> prior_std={prior_std}", "fatal"),
        ("A5", "RTK differential age",
         (kp["rtk_diff_age"].max() < 10) if kp["rtk_diff_age"].notna().any() else True,
         (f"median {kp['rtk_diff_age'].median():.2f} s, "
          f"max {kp['rtk_diff_age'].max():.2f} s"
          if kp["rtk_diff_age"].notna().any() else "field absent"), "warning"),
        ("A6", "survey extent", True,
         f"{span_x:.0f} x {span_y:.0f} m, native GSD "
         f"{stats['gsd_native_m'] * 100:.2f} cm/px", "branch"),
        ("A7", "exposure consistency", kp["iso"].nunique() <= 20,
         f"ISO {kp['iso'].min():.0f}-{kp['iso'].max():.0f} "
         f"({kp['iso'].nunique()} values), "
         f"{kp['exposure_s'].nunique()} exposures, "
         f"{kp['fnumber'].nunique()} apertures", "warning"),
        ("A8", "single sortie", kp["sortie"].nunique() == 1,
         f"{kp['sortie'].nunique()} sorties", "warning"),
    ]
    df = pd.DataFrame(checks, columns=["id", "rule", "_ok", "observed", "severity"])
    df["result"] = np.where(df["_ok"], "pass", "fail")
    df = df[["id", "rule", "result", "severity", "observed"]]

    extra = {"ground_w": ground_w, "ground_h": ground_h, "cov_r": cov_r,
             "fwd_ov": fwd_ov, "side_ov": side_ov, "fwd_step": fwd_step,
             "side_step": side_step, "n_pairs": n_pairs,
             "comp_sizes": comp_sizes, "prior_std": list(prior_std),
             "pos_quality": pos_quality, "span_x": span_x, "span_y": span_y,
             "hole_frac": hole_frac, "hole_m2": hole_m2, "core_m2": core_m2,
             "cover_med": cover_med, "n_sorties": int(kp["sortie"].nunique())}
    return df, kp, extra


# ---------------------------------------------------------------------------
# outputs
# ---------------------------------------------------------------------------

def _build_profile(ev, kp, stats, extra, has_dewarp, uniq_fn) -> dict:
    w_img, h_img = stats["w_img"], stats["h_img"]
    if has_dewarp:
        values = [float(v) for v in uniq_fn("dewarp_data")[0].split(";")[-1].split(",")]
        d = dict(zip(["fx", "fy", "cx_off", "cy_off", "k1", "k2", "p1", "p2", "k3"],
                     values))
        rgb_kp = kp[kp["master_is_rgb"]]
        cx = float(rgb_kp["cal_cx"].median()) if rgb_kp["cal_cx"].notna().any() else w_img / 2
        cy = float(rgb_kp["cal_cy"].median()) if rgb_kp["cal_cy"].notna().any() else h_img / 2
        # FULL_OPENCV (model_id 6) instead of OPENCV: the OPENCV model only
        # holds k1,k2,p1,p2 and silently drops the factory k3. With k3 around
        # -0.027 the truncation leaves a ~44 px radial model error at the image
        # corners, which bundle adjustment can only absorb by bending the whole
        # reconstruction into a dome. Parameter order: fx fy cx cy k1 k2 p1 p2
        # k3 k4 k5 k6, with the unused k4..k6 set to zero.
        camera = {
            "camera_model": "FULL_OPENCV", "model_id": 6,
            "params": [d["fx"], d["fy"], cx + d["cx_off"], cy + d["cy_off"],
                       d["k1"], d["k2"], d["p1"], d["p2"],
                       d["k3"], 0.0, 0.0, 0.0],
            "dist_coeffs": [d["k1"], d["k2"], d["p1"], d["p2"], d["k3"]],
            "lock_intrinsics": True, "focal_px": d["fx"],
            "note": "factory calibration from DewarpData (incl. k3), "
                    "intrinsics locked",
        }
    else:
        focal_mm = float(kp["focal_mm"].median()) if kp["focal_mm"].notna().any() else None
        camera = {
            "camera_model": "SIMPLE_RADIAL", "model_id": 2, "params": None,
            "dist_coeffs": None, "lock_intrinsics": False, "focal_px": None,
            "note": f"no DewarpData; degraded path using the EXIF focal length "
                    f"({focal_mm} mm) as the initial value with intrinsics "
                    f"refined by bundle adjustment",
        }
    return {
        "drone_model": (uniq_fn("drone_model") or ["unknown"])[0],
        "image_size": [w_img, h_img],
        "flight_altitude_m": stats["alt_med"],
        "gsd_native_m": stats["gsd_native_m"],
        "ground_w_m": extra["ground_w"], "ground_h_m": extra["ground_h"],
        "coverage_radius_m": extra["cov_r"],
        "pos_quality": extra["pos_quality"],
        "prior_std_auto": extra["prior_std"],
        **camera,
    }


def _write_outputs(out_dir: Path, images_dir: Path, ev, kp, scan, stats, extra,
                   gate_df, filter_df, adv_df, profile, filename_filter) -> dict:
    rule_cols = [c for c in ev.columns if c.startswith(("drop_F", "warn_F"))]

    def reason(row) -> str:
        hit = [c.split("_", 2)[-1] for c in rule_cols
               if c.startswith("drop_F") and row[c]]
        return "|".join(hit)

    # 1. event level, every field plus every rule flag
    ev_out = ev.copy()
    ev_out["keep"] = ~ev_out["drop"]
    ev_out["drop_reason"] = ev_out.apply(reason, axis=1)
    ev_out = ev_out.drop(columns=["_key"])
    front = ["master", "event", "keep", "drop", "drop_reason"] + rule_cols
    ev_out = ev_out[front + [c for c in ev_out.columns if c not in front]]
    ev_out.to_csv(out_dir / "preflight_events.csv", index=False, encoding="utf-8")

    # 2. file level, one row per scanned file
    by_key = ev.set_index("_key")
    rows = []
    for path in scan["all_files"]:
        rec = by_key.loc[_capture_key(path)]
        upper = path.name.upper()
        rows.append({
            "filename": path.name,
            "relpath": str(path.relative_to(images_dir)),
            "kind": ("rgb_master" if upper.endswith("_D.JPG")
                     else "multispectral" if "_MS_" in upper else "other"),
            "ext": path.suffix.upper(),
            "size_MB": round(path.stat().st_size / 1024 ** 2, 2),
            "event": rec["event"], "is_master": path.name == rec["master"],
            "n_files_in_event": int(rec["n_files"]), "sortie": int(rec["sortie"]),
            "keep": bool(not rec["drop"]), "drop_reason": reason(rec),
            "sent_to_colmap": bool((not rec["drop"]) and
                                   (filename_filter is None
                                    or filename_filter in path.name)),
            "gimbal_pitch": rec["gimbal_pitch"], "gimbal_roll": rec["gimbal_roll"],
            "gimbal_yaw": rec["gimbal_yaw"], "zenith_deg": rec["zenith_deg"],
            "rel_alt": rec["rel_alt"], "speed_ms": rec["speed_ms"],
            "blur_m": rec["blur_m"], "lat": rec["lat"], "lon": rec["lon"],
            "datetime": rec["datetime"],
        })
    files_df = pd.DataFrame(rows)
    files_df.to_csv(out_dir / "preflight_files.csv", index=False, encoding="utf-8")

    # 3. the image list handed to COLMAP, and the rejected file paths
    keep_keys = set(kp["_key"])
    kept = [p for p in scan["all_files"] if _capture_key(p) in keep_keys]
    dropped = [p for p in scan["all_files"] if _capture_key(p) not in keep_keys]
    image_paths = [p for p in kept
                   if filename_filter is None or filename_filter in p.name]
    (out_dir / "image_names.txt").write_text(
        "\n".join(p.name for p in image_paths) + "\n", encoding="utf-8")
    (out_dir / "preflight_dropped.txt").write_text(
        "\n".join(str(p) for p in dropped), encoding="utf-8")

    # 4. camera profile
    (out_dir / "drone_profile.json").write_text(
        json.dumps(profile, indent=2, default=str), encoding="utf-8")

    # 5. audit report
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "images_dir": str(images_dir),
        "n_files": len(scan["all_files"]), "n_events": len(ev),
        "n_kept": len(kp), "n_dropped": int(ev["drop"].sum()),
        "drop_frac": round(stats["drop_frac"], 4),
        "pitch_margin_deg": round(stats["margin_pitch"], 2),
        "gate": gate_df.to_dict("records"),
        "filter": filter_df.to_dict("records"),
        "advisor": adv_df.to_dict("records"),
        "dropped_events": sorted(ev.loc[ev["drop"], "master"].tolist()),
    }
    (out_dir / "preflight_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8")

    return {"n_images_to_colmap": len(image_paths), "n_dropped_files": len(dropped)}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    cfg_pf = cfg["preflight"]
    out_dir = ws.stage(NAME)

    scan = _scan(ws.images_dir, cfg_pf, log)
    ev, time_field = _build_events(scan, ws.images_dir)
    lat0, lon0 = _add_derived(ev, cfg_pf["sortie_gap_s"])
    log.detail(f"time source: {time_field or 'file name'}")
    log.detail(f"origin lat0={lat0:.8f} lon0={lon0:.8f}")

    gate_df, has_dewarp, fx_px = _run_gate(ev, scan, cfg_pf)
    rgb_ev = ev[ev["master_is_rgb"]]

    def uniq_fn(col: str) -> list:
        return list(rgb_ev[col].replace("", np.nan).dropna().unique())

    gate_fail = gate_df[gate_df["result"] == "fail"]
    log.item("gate", "pass" if gate_fail.empty
             else f"{len(gate_fail)} failed ({', '.join(gate_fail['id'])})")

    filter_df, stats = _run_filter(ev, cfg_pf, fx_px)
    n_sorties = int(ev["sortie"].nunique())
    if n_sorties > 1:
        log.info(f"{n_sorties} sorties detected (gap > {cfg_pf['sortie_gap_s']:.0f}s); "
                 f"processing them together")
    reasons = {c.split("_", 2)[-1]: int(ev[c].sum())
               for c in ev.columns if c.startswith("drop_F") and ev[c].sum()}
    log.item("filter", f"dropped {int(ev['drop'].sum())}/{len(ev)} "
                       f"({stats['drop_frac']:.1%})"
                       + (f"   " + " ".join(f"{k}={v}" for k, v in reasons.items())
                          if reasons else ""))

    adv_df, kp, extra = _run_advisor(ev, cfg, stats, fx_px)
    log.item("advisor", f"forward {extra['fwd_ov']:.0%}  side {extra['side_ov']:.0%}  "
                        f"coverage holes {extra['hole_frac']:.1%}")

    profile = _build_profile(ev, kp, stats, extra, has_dewarp, uniq_fn)
    written = _write_outputs(out_dir, ws.images_dir, ev, kp, scan, stats, extra,
                             gate_df, filter_df, adv_df, profile,
                             cfg_pf["filename_filter"])
    log.item("output", f"{written['n_images_to_colmap']} images for COLMAP")

    # Collect every failed check across the three layers.
    fatal, warnings = [], []
    for df in (gate_df, filter_df, adv_df):
        for _, r in df[df["result"] == "fail"].iterrows():
            entry = f"[{r['id']}] {r['rule']}: {r['observed']}"
            (fatal if r["severity"] == "fatal" else warnings).append(entry)

    for entry in warnings:
        log.warn(entry)

    metrics = {
        "n_files": len(scan["all_files"]), "n_events": len(ev),
        "n_kept_events": len(kp),
        "n_images_to_colmap": written["n_images_to_colmap"],
        "drop_frac": round(stats["drop_frac"], 4),
        "fwd_overlap": round(extra["fwd_ov"], 4),
        "side_overlap": round(extra["side_ov"], 4),
        "hole_frac": round(extra["hole_frac"], 4),
        "gsd_native_cm": (round(stats["gsd_native_m"] * 100, 3)
                          if stats["gsd_native_m"] == stats["gsd_native_m"] else None),
        "n_sorties": extra["n_sorties"],
        "n_fatal": len(fatal), "n_warnings": len(warnings),
        "lat0": lat0, "lon0": lon0,
    }

    if fatal and cfg_pf["strict"]:
        raise FatalCheck(fatal, "--set preflight.strict=false")
    for entry in fatal:
        log.warn(f"IGNORED {entry}")
    return metrics


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__], "run preflight checks"))
