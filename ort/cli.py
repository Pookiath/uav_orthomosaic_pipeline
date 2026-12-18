"""
Command line entry points and stage scheduling.

Responsibilities:
  1. Three-level logging (quiet / normal / verbose)
  2. Stage wrapper: check _meta.json, skip or run, then write meta
  3. Argument parsing for --config / --set / --dataset / --force / --force-from
  4. A standalone entry point reused by each module's __main__ block

Stage protocol, implemented by every module:
  NAME       module name, matching a key in Workspace.LAYOUT
  OUTPUTS    output file names used as the completion check
  params()   snapshot of the parameters this module actually reads
  upstream() fingerprints of upstream products
  run()      executes and returns a metrics dict

Nothing is ever prompted interactively: fatal problems exit with code 2 and
warnings are printed before continuing. Batch jobs have no stdin, so a prompt
would hang the job until its wall-clock limit expires.
"""

from __future__ import annotations

import sys
import time
import argparse
from pathlib import Path
from typing import Any, Callable, Protocol

from .config import load_config, resolve_dataset, ConfigError, DatasetError
from .paths import Workspace, MetaError

__all__ = ["Log", "Stage", "StageError", "FatalCheck", "run_stage",
           "build_parser", "standalone", "prepare"]

EXIT_OK = 0
EXIT_USAGE = 1
EXIT_CHECK_FAILED = 2
EXIT_RUNTIME = 3


class StageError(Exception):
    """A stage failed for a reason the user can act on."""


class FatalCheck(StageError):
    """Data quality checks failed. Carries the list of failed rules."""

    def __init__(self, rules: list[str], override_flag: str) -> None:
        self.rules = rules
        self.override_flag = override_flag
        super().__init__(f"{len(rules)} fatal check(s) failed")


# ---------------------------------------------------------------------------
# logging
# ---------------------------------------------------------------------------

class Log:
    """Minimal level-aware printer. Everything goes to stdout, flushed, so
    `tail -f` on a Slurm log shows progress as it happens."""

    LEVELS = {"quiet": 0, "normal": 1, "verbose": 2}

    def __init__(self, level: str = "normal") -> None:
        self.level = self.LEVELS.get(level, 1)
        self._t0 = time.time()

    def _emit(self, text: str) -> None:
        print(text, flush=True)

    def head(self, text: str) -> None:
        if self.level >= 1:
            self._emit(f"\n[{text}]")

    def item(self, label: str, value: str) -> None:
        if self.level >= 1:
            self._emit(f"  {label:<10s} {value}")

    def info(self, text: str) -> None:
        if self.level >= 1:
            self._emit(f"  {text}")

    def detail(self, text: str) -> None:
        if self.level >= 2:
            self._emit(f"    {text}")

    def warn(self, text: str) -> None:
        self._emit(f"  ! {text}")

    def error(self, text: str) -> None:
        print(f"  x {text}", file=sys.stderr, flush=True)

    def skip(self, name: str, reason: str) -> None:
        if self.level >= 1:
            self._emit(f"\n[{name}] skipped ({reason})")

    def elapsed(self) -> float:
        return time.time() - self._t0


# ---------------------------------------------------------------------------
# stage protocol
# ---------------------------------------------------------------------------

class Stage(Protocol):
    NAME: str
    OUTPUTS: list[str]

    @staticmethod
    def params(cfg: dict) -> dict: ...

    @staticmethod
    def upstream(ws: Workspace) -> dict[str, str | None]: ...

    @staticmethod
    def run(cfg: dict, ws: Workspace, log: Log) -> dict: ...


def run_stage(
    stage: Any,
    cfg: dict,
    ws: Workspace,
    log: Log,
    force: bool = False,
    directory: Path | None = None,
) -> dict:
    """Run one stage unless its previous output is still valid.

    Returns the metrics dict, either freshly computed or read back from the
    existing metadata so that downstream summaries stay complete after a skip.
    """
    name = stage.NAME
    if directory is None:
        directory = (stage.directory(ws) if hasattr(stage, "directory")
                     else ws.stage(name))
    out_dir = directory
    meta_name = getattr(stage, "META_NAME", "_meta.json")
    params = stage.params(cfg)
    upstream = stage.upstream(ws)

    if not force:
        try:
            current, reason = ws.is_current(out_dir, params, stage.OUTPUTS,
                                            upstream, meta_name)
        except MetaError as exc:
            current, reason = False, str(exc)
        if current:
            log.skip(name, reason)
            meta = ws.read_meta(out_dir, meta_name) or {}
            return meta.get("metrics", {})
        log.head(f"{name}: {reason}")
    else:
        log.head(f"{name}: forced")

    started = time.time()
    metrics = stage.run(cfg, ws, log) or {}
    ws.write_meta(out_dir, name, params, stage.OUTPUTS, upstream=upstream,
                  metrics=metrics, started=started, meta_name=meta_name)
    log.detail(f"{name} finished in {time.time() - started:.1f}s")
    return metrics


# ---------------------------------------------------------------------------
# argument parsing
# ---------------------------------------------------------------------------

def build_parser(description: str, with_pipeline_flags: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("-c", "--config", metavar="FILE",
                   help="YAML file whose keys override config.default.yaml")
    p.add_argument("--set", dest="overrides", action="append", metavar="KEY=VALUE",
                   default=[], help="override a single key, e.g. "
                                    "--set compose.target_gsd_cm=1.0")
    p.add_argument("-d", "--dataset", metavar="NAME",
                   help="dataset sub-directory under data_root, or an absolute path")
    p.add_argument("--images", metavar="DIR",
                   help="image directory, bypassing data_root discovery")
    p.add_argument("-f", "--force", action="store_true",
                   help="recompute even when the previous output is still valid")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    if with_pipeline_flags:
        p.add_argument("--force-from", metavar="STAGE",
                       help="recompute this stage and everything after it")
        p.add_argument("--only", metavar="STAGE", action="append", default=[],
                       help="run only these stages (repeatable)")
        p.add_argument("--no-push", action="store_true",
                       help="do not copy results back to persistent storage")
    return p


def prepare(args: argparse.Namespace) -> tuple[dict, Workspace, Log]:
    """Turn parsed arguments into a validated config, workspace and logger."""
    overrides = list(args.overrides)
    if args.dataset:
        overrides.append(f"paths.dataset={args.dataset}")
    if args.verbose:
        overrides.append("logging.level=verbose")
    elif args.quiet:
        overrides.append("logging.level=quiet")

    cfg = load_config(args.config, overrides)
    dataset = resolve_dataset(cfg)

    if getattr(args, "images", None):
        images = Path(args.images).expanduser().resolve()
        if not images.is_dir():
            raise DatasetError(f"image directory not found: {images}")
        from .config import normalise_dataset_name
        dataset_id, label = normalise_dataset_name(images.name)
        dataset = {
            "images_dir": images,
            "dataset_id": dataset_id,
            "label": label,
            "source_dir": images.name,
            "out_dir": Path(cfg["paths"]["outputs_root"]) / dataset_id,
        }

    log = Log(cfg["logging"]["level"])
    ws = Workspace(cfg, dataset)
    return cfg, ws, log


def standalone(stage: Any, description: str | None = None) -> int:
    """Entry point for `python -m ort.<module>`.

    Pulls existing results from persistent storage, runs the single stage, then
    pushes back. Returns a process exit code.
    """
    parser = build_parser(description or f"run the {stage.NAME} stage")
    args = parser.parse_args()

    try:
        cfg, ws, log = prepare(args)
    except (ConfigError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    log.head("workspace")
    for line in ws.describe().splitlines():
        log.info(line.strip() if line.startswith(" ") else line)

    pulled = ws.pull()
    if pulled:
        log.detail(f"pulled existing results in {pulled:.1f}s")

    try:
        run_stage(stage, cfg, ws, log, force=args.force)
    except FatalCheck as exc:
        log.error(f"{stage.NAME}: {len(exc.rules)} fatal check(s) failed")
        for rule in exc.rules:
            log.error(f"  {rule}")
        log.error(f"override with {exc.override_flag}")
        return EXIT_CHECK_FAILED
    except StageError as exc:
        log.error(f"{stage.NAME}: {exc}")
        return EXIT_RUNTIME
    finally:
        pushed = ws.push()
        if pushed:
            log.detail(f"pushed results in {pushed:.1f}s")

    log.head("done")
    log.info(f"total {log.elapsed():.1f}s")
    return EXIT_OK
