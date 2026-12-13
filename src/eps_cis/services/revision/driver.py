"""``eps-cis revision``: the grid, the timing and the outputs, in that order (ADR-035)."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from eps_cis.services.revision.grid import stage_names
from eps_cis.services.revision.provenance import collect
from eps_cis.services.revision.runner import (
    code_fingerprint,
    dataset_entries,
    default_workers,
    plan,
    run_grid,
)

PARTS = ("grid", "timing", "outputs")
"""The parts of the command, in the order they run."""
SEEDS = tuple(range(10))
"""The seeds of the grid."""


@dataclass(frozen=True)
class RevisionSettings:
    """What ``eps-cis revision`` runs."""

    output: Path = Path("exports") / "revision"
    stages: str = "all"
    """``all`` or stage names (``main,no-class,decrement``)."""
    datasets: tuple[str, ...] = ()
    """Dataset ids; empty: the 16 of the folder."""
    seeds: tuple[int, ...] = SEEDS
    workers: int | None = None
    parts: str = "all"
    """``all`` or part names (``grid,timing,outputs``)."""
    command: str = "eps-cis revision"
    root: Path | None = None
    """The project folder (its ``datasets/``); the working folder by default."""

    def part_names(self) -> tuple[str, ...]:
        """The parts to run, in their order."""
        chosen = {part.strip() for part in self.parts.split(",") if part.strip()}
        if not chosen or "all" in chosen:
            return PARTS
        unknown = sorted(chosen - set(PARTS))
        if unknown:
            raise ValueError(f"unknown part {unknown[0]!r}; choose from {', '.join(PARTS)}, all")
        return tuple(part for part in PARTS if part in chosen)


class _Log:
    """Progress lines to the console and to ``<output>/logs/revision.log``."""

    def __init__(self, output: Path, echo: Callable[[str], None]) -> None:
        self.path = output / "logs" / "revision.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def __call__(self, line: str) -> None:
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{stamp} {line}\n")
        self.echo(line)


def run_grid_part(settings: RevisionSettings, log: Callable[[str], None]) -> None:
    """Run every cell of the grid that is not saved yet."""
    entries = dataset_entries(settings.root, settings.datasets or None)
    fingerprint = code_fingerprint()
    stages = stage_names(settings.stages)
    todo, done = plan(entries, stages, settings.seeds, settings.output, fingerprint)
    workers = settings.workers or default_workers()
    found = collect(settings.command, settings.root).with_settings(
        stages=list(stages),
        datasets=[entry.id for entry in entries],
        seeds=list(settings.seeds),
        workers=workers,
        code_fingerprint=fingerprint,
        cells_to_run=len(todo),
        cells_saved=done,
    )
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    manifest = settings.output / "logs" / f"grid-{stamp}.json"
    manifest.write_text(
        json.dumps(found.as_dict(), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    log(
        f"grid: {len(todo)} cells to run, {done} saved · stages {', '.join(stages)} · "
        f"{len(entries)} datasets · seeds {settings.seeds[0]}–{settings.seeds[-1]} · "
        f"{workers} workers · code {fingerprint[:12]}"
    )
    if todo:
        start = time.perf_counter()
        run_grid(
            todo,
            settings.output,
            root=settings.root,
            workers=workers,
            fingerprint=fingerprint,
            progress=log,
        )
        log(f"grid: done in {(time.perf_counter() - start) / 60:.1f} min")


def run_revision(settings: RevisionSettings, progress: Callable[[str], None] | None = None) -> None:
    """Run the parts of ``eps-cis revision``."""
    log = _Log(settings.output, progress or (lambda line: None))
    parts = settings.part_names()
    log(f"start: {settings.command} · parts {', '.join(parts)}")
    if "grid" in parts:
        run_grid_part(settings, log)
    if "timing" in parts:
        from eps_cis.services.revision.timing import run_timing

        run_timing(settings, log)
    if "outputs" in parts:
        from eps_cis.services.revision.outputs import write_outputs

        write_outputs(settings, log)


__all__ = ["PARTS", "SEEDS", "RevisionSettings", "run_revision"]
