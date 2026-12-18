"""
Pipeline entry point.

Usage:
  python -m ort.run --config run.yaml
  python -m ort.run --config run.yaml --set compose.target_gsd_cm=1.0
  python -m ort.run --force-from planes
  python -m ort.run --only preflight --only geopairs

Stage order and dependencies:
  preflight -> geopairs -> matching -> database -> mapping
            -> parse -> planes -> geometry -> compose

Each stage decides for itself whether it can be skipped, by comparing the
parameters and upstream fingerprints recorded in its _meta.json. --force-from
recomputes a stage and everything after it, which is the usual intent: changing
a parameter of the planes stage should also invalidate geometry and compose.

Results are pulled from persistent storage into node-local scratch at the
start and pushed back at the end. The push runs in a finally block so that work
already completed survives a wall-clock kill or a mid-pipeline failure.

Nothing is prompted interactively: fatal checks exit with code 2 and warnings
are printed before continuing. Batch jobs have no stdin, so a prompt would hang
the job until its time limit expires.
"""

from __future__ import annotations

import sys
import importlib
from pathlib import Path

from .cli import (Log, FatalCheck, StageError, run_stage, build_parser,
                  prepare, EXIT_OK, EXIT_USAGE, EXIT_CHECK_FAILED, EXIT_RUNTIME)
from .config import ConfigError, DatasetError
from .paths import Workspace

# Execution order. Every entry is a module under ort/ implementing the stage
# protocol described in cli.py.
STAGES = [
    "preflight",
    "geopairs",
    "matching",
    "database",
    "mapping",
    "parse",
    "planes",
    "geometry",
    "compose",
]


def _load(name: str):
    return importlib.import_module(f".{name}", package="ort")


def _stage_directory(stage, cfg: dict, ws: Workspace) -> Path | None:
    """Composition resolves its own directory from the output resolution."""
    if stage.NAME == "compose":
        from .compose import _resolve_directory
        return _resolve_directory(cfg, ws)
    return None


def _select(names: list[str], only: list[str], force_from: str | None
            ) -> tuple[list[str], set[str]]:
    """Return the stages to visit and the subset that must be recomputed."""
    selected = names
    if only:
        unknown = [n for n in only if n not in names]
        if unknown:
            raise ConfigError(f"unknown stage(s): {', '.join(unknown)}\n"
                              f"  available: {', '.join(names)}")
        selected = [n for n in names if n in only]

    forced: set[str] = set()
    if force_from:
        if force_from not in names:
            raise ConfigError(f"unknown stage: {force_from}\n"
                              f"  available: {', '.join(names)}")
        # Everything from that point onwards, intersected with the selection so
        # that --only and --force-from compose instead of one silently winning.
        forced = set(names[names.index(force_from):]) & set(selected)

    return selected, forced


def main(argv: list[str] | None = None) -> int:
    parser = build_parser("run the full orthomosaic pipeline",
                          with_pipeline_flags=True)
    args = parser.parse_args(argv)

    try:
        cfg, ws, log = prepare(args)
        order, forced = _select(STAGES, args.only, args.force_from)
    except (ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    log.head("workspace")
    for line in ws.describe().splitlines():
        log.info(line.strip())

    pulled = ws.pull()
    if pulled:
        log.detail(f"pulled existing results in {pulled:.1f}s")

    summary: dict[str, dict] = {}
    status = EXIT_OK

    try:
        for name in order:
            stage = _load(name)
            force = args.force or name in forced
            directory = _stage_directory(stage, cfg, ws)
            summary[name] = run_stage(stage, cfg, ws, log,
                                      force=force, directory=directory)
    except FatalCheck as exc:
        log.error(f"{len(exc.rules)} fatal check(s) failed:")
        for rule in exc.rules:
            log.error(f"  {rule}")
        log.error(f"override with {exc.override_flag}")
        status = EXIT_CHECK_FAILED
    except StageError as exc:
        log.error(str(exc))
        status = EXIT_RUNTIME
    except KeyboardInterrupt:
        log.error("interrupted")
        status = EXIT_RUNTIME
    finally:
        pushed = ws.push()
        if pushed:
            log.detail(f"pushed results in {pushed:.1f}s")

    if status == EXIT_OK:
        _report(summary, ws, log)
    return status


def _report(summary: dict, ws: Workspace, log: Log) -> None:
    log.head("summary")
    pf = summary.get("preflight", {})
    if pf:
        log.item("images", f"{pf.get('n_images_to_colmap')} of "
                           f"{pf.get('n_events')} events kept")
    parsed = summary.get("parse", {})
    if parsed:
        log.item("registered", f"{parsed.get('n_registered')} "
                               f"({parsed.get('registration_ratio', 0):.1%}), "
                               f"{parsed.get('n_points')} points")
    planes = summary.get("planes", {})
    if planes:
        log.item("alignment", f"scale {planes.get('scale')}, residual "
                              f"{planes.get('residual_mean_m')} m")
    composed = summary.get("compose", {})
    if composed:
        log.item("mosaic", f"{composed.get('canvas_width')} x "
                           f"{composed.get('canvas_height')} px at "
                           f"{composed.get('target_gsd_cm')} cm/px, "
                           f"{composed.get('coverage_ratio', 0):.1%} covered")
        log.item("file", f"{ws.final_dir}/ortho_gsd_*/{composed.get('file')}  "
                         f"{composed.get('file_size_mb')} MB")
    log.info(f"total {log.elapsed():.1f}s")


if __name__ == "__main__":
    sys.exit(main())
