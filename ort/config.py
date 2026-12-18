"""
Configuration loading and validation.

Responsibilities:
  1. Load config.default.yaml and deep-merge the user's run.yaml on top
  2. Expand ${ENV_VAR} inside path values
  3. Validate unknown keys, types and numeric ranges (hand-written, no pydantic)
  4. Auto-discover the dataset directory under data_root
  5. Normalise the dataset name:
     DJI_200001011200_001_DemoField
     -> id: DJI_200001011200_001   label: DemoField

Parameter groups mirror the pipeline modules one to one, so each module can
store its own section verbatim in _meta.json and compare the whole section to
decide whether its outputs are stale.
"""

from __future__ import annotations

import os
import re
import copy
from pathlib import Path
from typing import Any

import yaml

__all__ = [
    "load_config",
    "resolve_dataset",
    "normalise_dataset_name",
    "ConfigError",
    "DatasetError",
]

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.default.yaml"

# DJI naming: DJI_<12-digit timestamp>_<3-digit index>[_<free label>]
_DJI_RE = re.compile(r"^(DJI_\d{12}_\d{3})(?:_(.*))?$")
_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z_0-9]*)\}")

# Numeric ranges enforced after merging. Keys are dotted paths.
# (low, high, inclusive_low, inclusive_high); None means unbounded.
_RANGES: dict[str, tuple] = {
    "preflight.header_bytes":          (1024, None, True, True),
    "preflight.scan_workers":          (1, 64, True, True),
    "preflight.sortie_gap_s":          (0, None, False, True),
    "preflight.seq_conflict_s":        (0, None, False, True),
    "preflight.flight_alt_fallback_m": (0, None, False, True),
    "preflight.files_per_event":       (1, None, True, True),
    "preflight.gps_coverage_min":      (0, 1, True, True),
    "preflight.nadir_tol_deg":         (0, 90, False, True),
    "preflight.max_blur_m":            (0, None, False, True),
    "preflight.min_margin_deg":        (0, 90, True, True),
    "preflight.max_drop_frac":         (0, 1, True, True),
    "preflight.min_fwd_overlap":       (0, 1, True, False),
    "preflight.min_side_overlap":      (0, 1, True, False),
    "preflight.min_keep_captures":     (3, None, True, True),
    "preflight.cover_grid_m":          (0, None, False, True),
    "preflight.min_cover":             (1, None, True, True),
    "preflight.max_hole_frac":         (0, 1, True, True),
    "geopairs.overlap_margin":         (1, None, True, True),
    "matching.min_matches_for_refine": (1, None, True, True),
    "matching.roma_min_matches":       (0, None, True, True),
    "matching.roma_gps_dist_factor":   (0, None, False, True),
    "matching.roma_max_matches_per_pair": (1, None, True, True),
    "database.roma_min_inliers":       (1, None, True, True),
    "database.roma_min_inlier_ratio":  (0, 1, True, True),
    "database.roma_keep_cap":          (1, None, True, True),
    "parse.min_registration_ratio":    (0, 1, False, True),
    "planes.local_plane_min_pts":      (3, None, True, True),
    "planes.local_plane_max_angle_deg": (0, 90, False, True),
    "compose.target_gsd_cm":           (0, None, False, True),
    "compose.tile_size":               (256, 16384, True, True),
    "compose.tiff_compression":        (0, 32946, True, True),
}

_CHOICES: dict[str, tuple] = {
    "logging.level": ("quiet", "normal", "verbose"),
}


class ConfigError(Exception):
    """Raised for malformed or invalid configuration."""


class DatasetError(Exception):
    """Raised when the dataset directory cannot be resolved."""


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _deep_merge(base: dict, override: dict, path: str = "") -> dict:
    """Merge override into a copy of base. Unknown keys raise ConfigError."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        dotted = f"{path}.{key}" if path else key
        if key not in out:
            raise ConfigError(
                f"unknown configuration key: {dotted}\n"
                f"  valid keys at this level: {', '.join(sorted(out)) or '(none)'}"
            )
        if isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val, dotted)
        else:
            out[key] = val
    return out


def _expand_env(value: Any) -> Any:
    """Recursively expand ${VAR} in strings. Missing variables raise."""
    if isinstance(value, str):
        def sub(m: re.Match) -> str:
            name = m.group(1)
            if name not in os.environ:
                raise ConfigError(
                    f"environment variable ${{{name}}} is referenced in the "
                    f"configuration but is not set"
                )
            return os.environ[name]
        return _ENV_RE.sub(sub, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _get(cfg: dict, dotted: str) -> Any:
    node: Any = cfg
    for part in dotted.split("."):
        node = node[part]
    return node


def _set(cfg: dict, dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], dict):
            raise ConfigError(f"unknown configuration key: {dotted}")
        node = node[part]
    if parts[-1] not in node:
        raise ConfigError(f"unknown configuration key: {dotted}")
    node[parts[-1]] = value


def _validate(cfg: dict) -> None:
    """Range and choice checks. Values of None are treated as 'use default'."""
    for dotted, (lo, hi, lo_inc, hi_inc) in _RANGES.items():
        try:
            val = _get(cfg, dotted)
        except KeyError:
            continue
        if val is None:
            continue
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ConfigError(f"{dotted}: expected a number, got {val!r}")
        if lo is not None and (val < lo if lo_inc else val <= lo):
            edge = ">=" if lo_inc else ">"
            raise ConfigError(f"{dotted}: must be {edge} {lo}, got {val}")
        if hi is not None and (val > hi if hi_inc else val >= hi):
            edge = "<=" if hi_inc else "<"
            raise ConfigError(f"{dotted}: must be {edge} {hi}, got {val}")

    for dotted, allowed in _CHOICES.items():
        val = _get(cfg, dotted)
        if val not in allowed:
            raise ConfigError(
                f"{dotted}: must be one of {', '.join(allowed)}, got {val!r}"
            )


def _coerce_scalar(text: str) -> Any:
    """Parse a --set value using YAML rules so 3.0/true/null behave as expected."""
    return yaml.safe_load(text)


def load_config(
    user_config: str | Path | None = None,
    overrides: list[str] | None = None,
) -> dict:
    """Load defaults, merge the user file, apply --set overrides, validate.

    overrides are "dotted.key=value" strings.
    """
    with open(DEFAULT_CONFIG, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if user_config is not None:
        path = Path(user_config)
        if not path.is_file():
            raise ConfigError(f"configuration file not found: {path}")
        with open(path, encoding="utf-8") as fh:
            user = yaml.safe_load(fh) or {}
        if not isinstance(user, dict):
            raise ConfigError(f"{path}: top level must be a mapping")
        cfg = _deep_merge(cfg, user)

    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"--set expects key=value, got {item!r}")
        key, _, raw = item.partition("=")
        _set(cfg, key.strip(), _coerce_scalar(raw.strip()))

    cfg["paths"] = _expand_env(cfg["paths"])
    _validate(cfg)
    return cfg


# ---------------------------------------------------------------------------
# dataset discovery
# ---------------------------------------------------------------------------

def normalise_dataset_name(folder_name: str) -> tuple[str, str | None]:
    """Return (dataset_id, label) for an image folder name.

    DJI folders are truncated to timestamp plus index, which is already unique;
    anything after that is treated as a human label and preserved separately.
    Non-DJI names are sanitised so they are safe as a directory name and as a
    subprocess argument.
    """
    m = _DJI_RE.match(folder_name)
    if m:
        return m.group(1), (m.group(2) or None)

    safe = re.sub(r"[^A-Za-z0-9._-]", "_", folder_name)[:64].strip("._-")
    if not safe:
        raise DatasetError(f"cannot derive a usable id from folder name {folder_name!r}")
    return safe, folder_name if safe != folder_name else None


def _count_images(directory: Path, filename_filter: str | None) -> int:
    exts = {".jpg", ".jpeg", ".tif", ".tiff", ".png"}
    n = 0
    for entry in directory.iterdir():
        if not entry.is_file() or entry.suffix.lower() not in exts:
            continue
        if filename_filter and filename_filter not in entry.name:
            continue
        n += 1
    return n


def resolve_dataset(cfg: dict) -> dict:
    """Resolve the dataset directory and derive every output path.

    Returns a dict with:
        images_dir   source images, untouched
        dataset_id   normalised, used as the output directory name
        label        free-form suffix from the folder name, or None
        source_dir   original folder name
        out_dir      outputs_root / dataset_id
    """
    data_root = Path(cfg["paths"]["data_root"])
    outputs_root = Path(cfg["paths"]["outputs_root"])
    filename_filter = cfg["preflight"]["filename_filter"]
    wanted = cfg["paths"]["dataset"]

    if wanted:
        candidate = Path(wanted)
        images_dir = candidate if candidate.is_absolute() else data_root / wanted
        if not images_dir.is_dir():
            raise DatasetError(f"dataset directory not found: {images_dir}")
    else:
        if not data_root.is_dir():
            raise DatasetError(
                f"data_root does not exist: {data_root}\n"
                f"  set paths.data_root, or pass --dataset with an absolute path"
            )
        found = []
        for entry in sorted(data_root.iterdir()):
            if not entry.is_dir():
                continue
            n = _count_images(entry, filename_filter)
            if n:
                found.append((entry, n))

        if not found:
            raise DatasetError(
                f"no dataset containing images found under {data_root}\n"
                f"  expected: {data_root}/<flight folder>/*{filename_filter or ''}*.JPG"
            )
        if len(found) > 1:
            listing = "\n".join(f"    {p.name:<45s} {n:5d} images" for p, n in found)
            raise DatasetError(
                f"{len(found)} datasets found under {data_root}:\n{listing}\n"
                f"  select one with:  --dataset {found[0][0].name}"
            )
        images_dir = found[0][0]

    dataset_id, label = normalise_dataset_name(images_dir.name)
    return {
        "images_dir": images_dir,
        "dataset_id": dataset_id,
        "label": label,
        "source_dir": images_dir.name,
        "out_dir": outputs_root / dataset_id,
    }
