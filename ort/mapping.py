"""
Global reconstruction - Phase 5.

Runs COLMAP's pose_prior_mapper, an incremental structure-from-motion solver
constrained by GPS priors. Farmland has highly repetitive texture, which makes
unconstrained SfM prone to drifting or splitting into fragments; anchoring each
image near its true position markedly improves robustness.

Prior standard deviations come from mapping.prior_std_override when set, and
otherwise from prior_std_auto, which preflight derives from the RTK status.
The split is deliberate: preflight only observes and derives, while overriding
is a run-time decision.

When drone_profile.lock_intrinsics is true, meaning a factory calibration was
found, both ba_refine_focal_length and ba_refine_extra_params are set to zero
so bundle adjustment leaves the intrinsics alone. This is what makes the
calibrated path more accurate than the degraded one.

multiple_models is disabled. A farmland survey should reconstruct as a single
connected model; several sub-models mean the data has a problem, and finding
out now is better than finding out after composition.

Anything in mapping.extra_options is appended to the command line. Low
flights with high overlap have short baselines: 15 m altitude with 83% forward
overlap gives a triangulation angle near 13 degrees, under COLMAP's default
init_min_tri_angle of 16, and the mapper reports "failed to create sparse
model" after trying a handful of initial pairs. Lowering the threshold through
extra_options fixes that without touching this file. The default is empty
because 16 is a reasonable conservative value that most datasets should keep.

This stage cannot resume. COLMAP's mapper restarts from scratch when
interrupted, so the wall-clock request on a cluster must leave it enough room.

Output:
  sparse/0/{cameras,images,points3D}.bin
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

from .cli import Log, StageError, standalone
from .paths import Workspace, fingerprint
from .geopairs import load_profile

NAME = "mapping"
OUTPUTS = ["0/cameras.bin", "0/images.bin", "0/points3D.bin"]

# Tail of the COLMAP stderr kept when the command fails.
_ERROR_TAIL_CHARS = 2000


def params(cfg: dict) -> dict:
    return dict(cfg["mapping"])


def upstream(ws: Workspace) -> dict[str, str | None]:
    return {
        "database": fingerprint(ws.database_path()),
        "drone_profile": fingerprint(ws.stage("preflight") / "drone_profile.json"),
    }


def resolve_colmap(cfg: dict) -> str:
    """COLMAP executable, in order: configuration, environment, PATH.

    On the Alliance clusters the binary carries its dependencies in its RPATH,
    so an absolute path works without loading the colmap module - which is
    preferable, since that module also injects an HDF5 build that breaks h5py.
    """
    explicit = cfg["paths"].get("colmap_bin")
    if explicit:
        return str(explicit)
    from_env = os.environ.get("COLMAP_BIN")
    if from_env:
        return from_env
    found = shutil.which("colmap")
    if not found:
        raise StageError(
            "COLMAP executable not found. Set paths.colmap_bin, export "
            "COLMAP_BIN, or put colmap on PATH"
        )
    return found


def resolve_prior_std(cfg: dict, profile: dict) -> tuple[list[float], str]:
    override = cfg["mapping"]["prior_std_override"]
    if override:
        values = list(override)
        if len(values) != 3:
            raise StageError(
                f"mapping.prior_std_override must have three values, "
                f"got {override!r}"
            )
        return values, "override"
    auto = profile.get("prior_std_auto")
    if not auto:
        raise StageError(
            "drone_profile.json has no prior_std_auto; rerun the preflight stage"
        )
    return list(auto), profile.get("pos_quality", "auto")


def check_capabilities(colmap: str, log: Log) -> None:
    """Verify the binary offers pose_prior_mapper and was built with CUDA.

    COLMAP prints its help on stderr, so both streams have to be captured.
    """
    try:
        proc = subprocess.run([colmap, "-h"], capture_output=True, text=True,
                              timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        raise StageError(f"cannot execute {colmap}: {exc}") from exc

    text = proc.stdout + proc.stderr
    if "pose_prior_mapper" not in text:
        raise StageError(
            f"{colmap} has no pose_prior_mapper sub-command; a newer COLMAP "
            f"build is required"
        )
    if "with CUDA" not in text:
        log.warn("COLMAP was built without CUDA; dense reconstruction is "
                 "unavailable and feature extraction falls back to the CPU")


def run(cfg: dict, ws: Workspace, log: Log) -> dict:
    profile = load_profile(ws)
    db_path = ws.database_path()
    if not db_path.is_file():
        raise StageError(f"missing {db_path}; run the database stage first")

    out_dir = ws.stage(NAME)
    colmap = resolve_colmap(cfg)
    check_capabilities(colmap, log)

    std, source = resolve_prior_std(cfg, profile)
    lock = bool(profile["lock_intrinsics"])
    log.item("priors", f"std {std} from {source}")
    log.item("intrinsics", "locked" if lock else "refined by bundle adjustment")

    # A previous partial model would be silently reused by COLMAP, so the
    # output directory is cleared first. This stage cannot resume anyway.
    for child in out_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)

    cmd = [
        colmap, "pose_prior_mapper",
        "--database_path", str(db_path),
        "--image_path", str(ws.images_dir),
        "--output_path", str(out_dir),
        "--prior_position_std_x", str(std[0]),
        "--prior_position_std_y", str(std[1]),
        "--prior_position_std_z", str(std[2]),
        "--use_robust_loss_on_prior_position", "1",
        "--Mapper.ba_refine_focal_length", "0" if lock else "1",
        "--Mapper.ba_refine_extra_params", "0" if lock else "1",
        "--Mapper.multiple_models", "0",
    ]

    extra = cfg["mapping"].get("extra_options") or {}
    if not isinstance(extra, dict):
        raise StageError(
            f"mapping.extra_options must be a mapping of flag to value, "
            f"got {type(extra).__name__}"
        )
    for key, value in extra.items():
        flag = str(key) if str(key).startswith("--") else f"--{key}"
        cmd += [flag, str(value)]
    if extra:
        log.item("extra", ", ".join(f"{k}={v}" for k, v in extra.items()))

    log.detail(" ".join(cmd))
    log.info("running pose_prior_mapper (no resume; this can take hours)")

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        output = proc.stderr or proc.stdout
        tail = output[-_ERROR_TAIL_CHARS:]
        hint = ""
        if "failed to create sparse model" in output:
            hint = (
                "\n\nNo initial image pair could be triangulated. On low "
                "flights with high overlap the baseline is often too short for "
                "COLMAP's default init_min_tri_angle of 16 degrees. Retry with:"
                "\n  --set 'mapping.extra_options="
                "{\"Mapper.init_min_tri_angle\": 4, "
                "\"Mapper.init_num_trials\": 500}'"
            )
        raise StageError(f"pose_prior_mapper failed with code "
                         f"{proc.returncode}:\n{tail}{hint}")

    models = sorted(d for d in out_dir.iterdir() if d.is_dir())
    if not models:
        raise StageError("pose_prior_mapper produced no model; the view graph "
                         "is probably disconnected")
    if len(models) > 1:
        log.warn(f"{len(models)} sub-models produced; only model 0 is used. "
                 f"This usually means the survey is not a single connected block")

    images_bin = out_dir / "0" / "images.bin"
    if not images_bin.is_file():
        raise StageError(f"expected {images_bin} but it was not written")

    size_mb = sum(p.stat().st_size for p in (out_dir / "0").iterdir()) / 1024 ** 2
    log.item("model", f"sparse/0  {size_mb:.1f} MB")

    return {
        "prior_std": std,
        "prior_std_source": source,
        "intrinsics_locked": lock,
        "n_models": len(models),
        "model_size_mb": round(size_mb, 1),
    }


if __name__ == "__main__":
    import sys
    sys.exit(standalone(sys.modules[__name__],
                        "run the GPS-constrained global reconstruction"))
