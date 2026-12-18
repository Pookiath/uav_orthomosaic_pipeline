"""
Output layout, scratch-disk handling and per-module completion state.

Responsibilities:
  1. Define the output directory layout, one sub-directory per module
  2. Prefer node-local scratch ($SLURM_TMPDIR) for heavy small-file I/O and
     copy results back to persistent storage.
     Measured on Nibi: 2.25 ms per 4K sync write on NFS against 0.19 ms on
     node-local NVMe. colmap.db (SQLite transactions) and the hloc HDF5 files
     (repeated open/close) are both dominated by small operations.
  3. Read, write and compare _meta.json so unchanged stages can be skipped

Staleness rules:
  - The module's own configuration section is compared field by field
  - Upstream fingerprints are compared
  - Small files are hashed; large files use (size, count). Modification times
    are unusable because copying between scratch and persistent storage
    refreshes them.

Write order is fixed: produce outputs, flush, then write meta. The presence of
_meta.json is the completion marker, so a job killed mid-stage simply reruns.
"""

from __future__ import annotations

import os
import json
import time
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Iterable

__all__ = ["Workspace", "MetaError"]

META_NAME = "_meta.json"
META_VERSION = 1

# Never copied between scratch and persistent storage: undistorted images are
# roughly the size of the originals and the raw canvas can reach tens of GB.
# Both are regenerable, and copying them costs more than recomputing.
_SYNC_EXCLUDE = ("undistorted", "*.npy", "__pycache__", ".ipynb_checkpoints")

# Files above this size are fingerprinted by (size, count) instead of content.
_HASH_LIMIT_BYTES = 32 * 1024 * 1024


class MetaError(Exception):
    """Raised when a metadata file is unreadable or inconsistent."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _pick_scratch(explicit: str | None) -> Path | None:
    """Return a usable scratch root, or None to work in place."""
    if explicit:
        p = Path(explicit)
        p.mkdir(parents=True, exist_ok=True)
        return p
    for var in ("SLURM_TMPDIR", "TMPDIR"):
        raw = os.environ.get(var)
        if raw and Path(raw).is_dir():
            return Path(raw)
    return None


def fingerprint(path: Path) -> str | None:
    """Cheap content fingerprint for a file or directory.

    Small files are hashed. Large files and directories fall back to size and
    entry count, which is enough to detect the append-only growth of the HDF5
    and database files this pipeline produces.
    """
    if not path.exists():
        return None
    if path.is_file():
        size = path.stat().st_size
        if size <= _HASH_LIMIT_BYTES:
            h = hashlib.sha256()
            with open(path, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return f"sha256:{h.hexdigest()[:32]}"
        return f"size:{size}"
    total = 0
    count = 0
    for entry in sorted(path.rglob("*")):
        if entry.is_file():
            total += entry.stat().st_size
            count += 1
    return f"dir:{count}:{total}"


class Workspace:
    """Directory layout plus completion state for one dataset.

    Every module writes into workspace.stage(name) and calls write_meta() as
    its last action.
    """

    # module name -> sub-directory. Stages sharing a directory with COLMAP's
    # own conventions keep those names.
    LAYOUT: dict[str, str] = {
        "preflight": "preflight",
        "geopairs":  "geopairs",
        "matching":  "hloc_outputs",
        "mapping":   "sparse",
        "parse":     "sparse_txt",
        "planes":    "planes",
        "geometry":  "geometry",
        # database lives at the workspace root, see database_path()
        # compose is resolved per resolution, see compose_dir()
    }

    # The database stage keeps COLMAP's own convention: colmap.db at the root
    # of the workspace, so hand-typed --database_path stays short.
    DATABASE_FILE = "colmap.db"
    DATABASE_META = "colmap.db_meta.json"

    def __init__(self, cfg: dict, dataset: dict) -> None:
        self.cfg = cfg
        self.dataset_id: str = dataset["dataset_id"]
        self.label: str | None = dataset["label"]
        self.source_dir: str = dataset["source_dir"]
        self.images_dir: Path = dataset["images_dir"]
        self.final_dir: Path = dataset["out_dir"]

        scratch = _pick_scratch(cfg["paths"]["work_root"])
        self.uses_scratch = scratch is not None
        self.root: Path = (
            scratch / "ort" / self.dataset_id if scratch else self.final_dir
        )

        self.final_dir.mkdir(parents=True, exist_ok=True)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- directories --------------------------------------------------------

    def stage(self, name: str) -> Path:
        """Return (and create) the working directory for a module."""
        if name not in self.LAYOUT:
            raise KeyError(f"unknown stage: {name}")
        d = self.root / self.LAYOUT[name]
        d.mkdir(parents=True, exist_ok=True)
        return d

    def database_path(self) -> Path:
        """COLMAP database, kept at the workspace root by convention."""
        return self.root / self.DATABASE_FILE

    def compose_dir(self, resolved_gsd_cm: float) -> Path:
        """Composition results, one directory per resolution so that variants
        coexist and switching back to a previous resolution is instant.

        The name always carries the resolution that was actually used, so the
        native-resolution case needs no special token: pass the value derived
        from flight altitude and focal length. The decimal point is written as
        'p' to keep the name from looking like a file with an extension.
        """
        if resolved_gsd_cm is None or resolved_gsd_cm <= 0:
            raise ValueError(f"resolved GSD must be positive, got {resolved_gsd_cm!r}")
        tag = f"{resolved_gsd_cm:.2f}".replace(".", "p")
        d = self.root / f"ortho_gsd_{tag}cm"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def undistorted_dir(self) -> Path:
        """Undistortion depends only on the camera intrinsics, so the cache is
        shared by every target resolution."""
        d = self.root / "undistorted"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # -- metadata -----------------------------------------------------------

    @staticmethod
    def read_meta(directory: Path, meta_name: str = META_NAME) -> dict | None:
        path = directory / meta_name
        if not path.is_file():
            return None
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh)
        except (OSError, json.JSONDecodeError) as exc:
            raise MetaError(f"{path}: {exc}") from exc

    def write_meta(
        self,
        directory: Path,
        module: str,
        params: dict,
        outputs: Iterable[str],
        upstream: dict[str, str | None] | None = None,
        metrics: dict | None = None,
        started: float | None = None,
        meta_name: str = META_NAME,
    ) -> None:
        """Write the completion marker. Call this only after outputs are on disk."""
        meta = {
            "meta_version": META_VERSION,
            "module": module,
            "dataset_id": self.dataset_id,
            "source_dir": self.source_dir,
            "label": self.label,
            "params": params,
            "upstream": upstream or {},
            "outputs": sorted(outputs),
            "metrics": metrics or {},
            "created": _utc_now(),
            "elapsed_s": round(time.time() - started, 1) if started else None,
        }
        tmp = directory / (meta_name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2, ensure_ascii=False, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        tmp.replace(directory / meta_name)

    def is_current(
        self,
        directory: Path,
        params: dict,
        outputs: Iterable[str],
        upstream: dict[str, str | None] | None = None,
        meta_name: str = META_NAME,
    ) -> tuple[bool, str]:
        """Decide whether a stage can be skipped.

        Returns (skippable, reason). The reason is meant to be printed when the
        stage is rerun, so the user can see what invalidated it.
        """
        meta = self.read_meta(directory, meta_name)
        if meta is None:
            return False, "no previous run"
        if meta.get("meta_version") != META_VERSION:
            return False, "metadata format changed"

        for name in outputs:
            if not (directory / name).exists():
                return False, f"missing output: {name}"

        old_params = meta.get("params", {})
        changed = [
            k for k in set(old_params) | set(params)
            if old_params.get(k) != params.get(k)
        ]
        if changed:
            return False, f"parameters changed: {', '.join(sorted(changed))}"

        old_up = meta.get("upstream", {})
        for key, value in (upstream or {}).items():
            if old_up.get(key) != value:
                return False, f"upstream changed: {key}"

        return True, "up to date"

    # -- scratch synchronisation -------------------------------------------

    def pull(self) -> float:
        """Copy existing results from persistent storage into scratch.

        Enables resuming across jobs: an interrupted run finds its HDF5 files
        and database already present and skips the finished stages.
        """
        if not self.uses_scratch:
            return 0.0
        return self._copy(self.final_dir, self.root)

    def push(self) -> float:
        """Copy results back to persistent storage.

        Scratch is wiped the moment the job ends, so this must run before exit.
        """
        if not self.uses_scratch:
            return 0.0
        return self._copy(self.root, self.final_dir)

    @staticmethod
    def _copy(src: Path, dst: Path) -> float:
        if not src.exists() or src.resolve() == dst.resolve():
            return 0.0
        t0 = time.time()
        shutil.copytree(
            src, dst,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns(*_SYNC_EXCLUDE),
        )
        return time.time() - t0

    # -- misc ---------------------------------------------------------------

    def describe(self) -> str:
        name = self.dataset_id + (f" ({self.label})" if self.label else "")
        where = "node-local scratch" if self.uses_scratch else "in place"
        return f"{name}\n  images  {self.images_dir}\n  work    {self.root} [{where}]\n  archive {self.final_dir}"
