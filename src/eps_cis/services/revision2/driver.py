"""``eps-cis revision2``: the replay, the theory checks, the memory and the outputs (ADR-040).

The command only reads ``exports/revision/`` and writes ``exports/revision2/``. It is resumable:
every replayed cell, every dataset's theory check and the memory measurement is a file that a later
run keeps. A replayed cell carries a key made of the code fingerprint of the round-1 cell and of
the replay's own code; a cell with another key is computed again.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import multiprocessing
import time
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from eps_cis.errors import DatasetError
from eps_cis.services.revision.driver import SEEDS
from eps_cis.services.revision.grid import STAGES, load_dataset
from eps_cis.services.revision.runner import (
    BASE_BYTES,
    BUDGET_SHARE,
    BYTES_PER_PAIR,
    available_memory,
    cache_folder,
    code_fingerprint,
    computing_form,
    dataset_entries,
    load_cell,
    single_thread_environment,
)
from eps_cis.services.revision2 import memory, theory
from eps_cis.services.revision2.replay import replay

PARTS = ("replay", "theory", "memory", "outputs")
"""The parts of the command, in the order they run."""
REPLAYED = ("main", "no-class")
"""The stages of round 1 that are replayed."""
WORKERS = 4
"""Worker processes by default: the memory of a small computer, not its cores, sets the limit."""


@dataclass(frozen=True)
class Revision2Settings:
    """What ``eps-cis revision2`` runs."""

    output: Path = Path("exports") / "revision2"
    source: Path = Path("exports") / "revision"
    """The folder of round 1: read, never written."""
    datasets: tuple[str, ...] = ()
    """Dataset ids; empty: the 16 of the folder."""
    seeds: tuple[int, ...] = SEEDS
    workers: int = WORKERS
    parts: str = "all"
    """``all`` or part names (``replay,theory,memory,outputs``)."""
    samples: int = theory.SAMPLES
    """Random samples of the theory check."""
    command: str = "eps-cis revision2"
    root: Path | None = None
    """The project folder (its ``datasets/``); the working folder by default."""

    def __post_init__(self) -> None:
        """Refuse to write into the folder of round 1.

        Raises:
            ValueError: ``output`` is ``source`` or lies inside it.
        """
        output, source = self.output.resolve(), self.source.resolve()
        if output == source or source in output.parents:
            raise ValueError("the outputs of round 1 are never written: choose another --output")

    def part_names(self) -> tuple[str, ...]:
        """The parts to run, in their order."""
        chosen = {part.strip() for part in self.parts.split(",") if part.strip()}
        if not chosen or "all" in chosen:
            return PARTS
        unknown = sorted(chosen - set(PARTS))
        if unknown:
            raise ValueError(f"unknown part {unknown[0]!r}; choose from {', '.join(PARTS)}, all")
        return tuple(part for part in PARTS if part in chosen)


def source_code(source: Path) -> str:
    """The code fingerprint of the round-1 cells, as ``exports/revision/`` records it.

    The recorded fingerprint finds the cells under any Python version; without a record (a folder
    that only holds cells) it is the fingerprint of the code now.
    """
    path = source / "provenance.json"
    if path.is_file():
        settings = json.loads(path.read_text(encoding="utf-8")).get("settings", {})
        if settings.get("code_fingerprint"):
            return str(settings["code_fingerprint"])
    return code_fingerprint()


def replay_key(fingerprint: str, stage: str) -> str:
    """The key of a replayed cell: the round-1 code, the stage and the replay's own code."""
    digest = hashlib.sha256(f"{fingerprint}\0{stage}\0".encode())
    folder = Path(__file__).parent
    for name in ("quota.py", "replay.py"):
        digest.update(computing_form((folder / name).read_text(encoding="utf-8")).encode("utf-8"))
    return digest.hexdigest()[:16]


def replay_path(out: Path, stage: str, dataset: str, seed: int) -> Path:
    """The file of a replayed cell."""
    return out / "cache" / stage / dataset / f"seed-{seed}.json"


def theory_path(out: Path, name: str) -> Path:
    """The file of a dataset's theory check (or of a part of the random samples)."""
    return out / "cache" / "theory" / f"{name}.json"


def write_json(path: Path, data: object, *, indent: int | None = None) -> None:
    """Write JSON through a temporary file, so that an interrupted run leaves no half file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + ".tmp.json")
    text = json.dumps(data, ensure_ascii=False, indent=indent, allow_nan=False)
    temporary.write_text(text + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_json(path: Path) -> Any:
    """The JSON of a file, or None when it does not exist."""
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ---------------------------------------------------------------------- the jobs (in workers)


def replay_job(
    stage: str, dataset: str, seed: int, source: str, out: str, root: str | None, code: str
) -> str:
    """Replay and save one cell."""
    entry = dataset_entries(Path(root) if root else None, [dataset])[0]
    cell = load_cell(cache_folder(Path(source), STAGES[stage], code), dataset, seed)
    if cell is None or not cell.predictions:
        raise DatasetError(
            f"{source} holds no cell {stage} · {dataset} · seed {seed}: run eps-cis revision first"
        )
    found = replay(load_dataset(entry, STAGES[stage]), cell)
    found["key"] = replay_key(code, stage)
    write_json(replay_path(Path(out), stage, dataset, seed), found)
    return f"{found['compared']} values equal to round 1"


def theory_job(dataset: str, out: str, root: str | None) -> str:
    """Check and save one dataset under the 16 variants."""
    entry = dataset_entries(Path(root) if root else None, [dataset])[0]
    found = theory.dataset_checks(load_dataset(entry, STAGES["main"]), dataset)
    write_json(theory_path(Path(out), dataset), found, indent=1)
    return "16 variants"


def random_job(samples: int, chunk: int, out: str) -> str:
    """Check and save one part of the random samples."""
    found = theory.random_checks(samples, chunk)
    write_json(theory_path(Path(out), f"random-{chunk}"), found, indent=1)
    return f"{samples} random samples × 16 variants"


@dataclass(frozen=True)
class Job:
    """One job of the pool."""

    label: str
    function: Callable[..., str]
    arguments: tuple[Any, ...]
    m: int
    """Objects of the dataset (decides the order and the estimated memory)."""

    def memory(self) -> float:
        """The estimated peak memory, in bytes (the estimate of round 1)."""
        return BASE_BYTES + BYTES_PER_PAIR * float(self.m) ** 2


def plan(settings: Revision2Settings, code: str) -> tuple[list[Job], int]:
    """The jobs whose files are missing or out of date, the largest first, and those saved."""
    parts = settings.part_names()
    root = str(settings.root) if settings.root else None
    out = str(settings.output)
    jobs: list[Job] = []
    saved = 0
    for entry in dataset_entries(settings.root, settings.datasets or None):
        m = entry.lab().m
        if "replay" in parts:
            for stage in REPLAYED:
                key = replay_key(code, stage)
                for seed in settings.seeds:
                    old = read_json(replay_path(settings.output, stage, entry.id, seed))
                    if old is not None and old.get("key") == key:
                        saved += 1
                        continue
                    arguments = (stage, entry.id, seed, str(settings.source), out, root, code)
                    label = f"replay · {stage} · {entry.id} · seed {seed}"
                    jobs.append(Job(label, replay_job, arguments, m))
        if "theory" in parts:
            if theory_path(settings.output, entry.id).is_file():
                saved += 1
            else:
                jobs.append(Job(f"theory · {entry.id}", theory_job, (entry.id, out, root), m))
    if "theory" in parts:
        size = settings.samples // theory.CHUNKS
        for chunk in range(theory.CHUNKS):
            old = read_json(theory_path(settings.output, f"random-{chunk}"))
            if old is not None and old.get("samples") == size:
                saved += 1
            else:
                jobs.append(Job(f"theory · random {chunk + 1}", random_job, (size, chunk, out), 14))
    jobs.sort(key=lambda job: -job.m)
    return jobs, saved


def run_jobs(jobs: Sequence[Job], workers: int, log: Callable[[str], None]) -> None:
    """Run the jobs in worker processes, within the memory that is free.

    Raises:
        Exception: The first failure, after the running jobs have finished.
    """
    single_thread_environment()
    pending = list(jobs)
    running: dict[Future[str], tuple[Job, float]] = {}
    failure: BaseException | None = None
    finished = 0
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, max_tasks_per_child=1) as pool:
        while pending or running:
            while pending and len(running) < workers and failure is None:
                used = sum(job.memory() for job, _ in running.values())
                limit = BUDGET_SHARE * (available_memory() + used)
                fits = [job for job in pending if not running or used + job.memory() <= limit]
                if not fits:
                    break
                pending.remove(fits[0])
                future = pool.submit(fits[0].function, *fits[0].arguments)
                running[future] = (fits[0], time.perf_counter())
            if not running:
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                job, start = running.pop(future)
                try:
                    text = future.result()
                except Exception as error:  # reported after the others finish
                    log(f"FAILED {job.label}: {error!r}")
                    failure = failure or error
                    continue
                finished += 1
                seconds = time.perf_counter() - start
                log(f"[{finished}/{len(jobs)}] {job.label}: {text} · {seconds:.1f} s")
            if failure is not None:
                pending.clear()
    if failure is not None:
        raise failure


class _Log:
    """Progress lines to the console and to ``<output>/logs/revision2.log``."""

    def __init__(self, output: Path, echo: Callable[[str], None]) -> None:
        self.path = output / "logs" / "revision2.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = echo

    def __call__(self, line: str) -> None:
        stamp = dt.datetime.now().isoformat(timespec="seconds")
        with self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{stamp} {line}\n")
        self.echo(line)


def memory_path(out: Path) -> Path:
    """The file of the memory measurement."""
    return out / "timing" / "selection_memory.json"


def run_revision2(
    settings: Revision2Settings, progress: Callable[[str], None] | None = None
) -> None:
    """Run the parts of ``eps-cis revision2``."""
    log = _Log(settings.output, progress or (lambda line: None))
    parts = settings.part_names()
    log(f"start: {settings.command} · parts {', '.join(parts)}")
    code = source_code(settings.source)
    if "replay" in parts or "theory" in parts:
        jobs, saved = plan(settings, code)
        log(
            f"jobs: {len(jobs)} to run, {saved} saved · {settings.workers} workers · "
            f"round-1 code {code[:12]}"
        )
        if jobs:
            start = time.perf_counter()
            run_jobs(jobs, settings.workers, log)
            log(f"jobs: done in {(time.perf_counter() - start) / 60:.1f} min")
    if "memory" in parts and not memory_path(settings.output).is_file():
        start = time.perf_counter()
        root = str(settings.root) if settings.root else None
        single_thread_environment()
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(1, mp_context=context, max_tasks_per_child=1) as pool:
            rows = pool.submit(memory.selection_memory, root).result()
        write_json(memory_path(settings.output), rows, indent=1)
        log(f"memory: the selection alone in {time.perf_counter() - start:.0f} s")
    if "outputs" in parts:
        from eps_cis.services.revision2.outputs import write_outputs

        write_outputs(settings, log)


__all__ = [
    "PARTS",
    "REPLAYED",
    "WORKERS",
    "Job",
    "Revision2Settings",
    "memory_path",
    "plan",
    "read_json",
    "replay_key",
    "replay_path",
    "run_jobs",
    "run_revision2",
    "source_code",
    "theory_path",
    "write_json",
]
