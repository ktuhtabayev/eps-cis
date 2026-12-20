# ε-CIS — ε-Compactness Instance Selection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25446122.svg)](https://doi.org/10.5281/zenodo.25446122)

Python implementation of **ε-Compactness Instance Selection (ε-CIS)** — *«Алгоритм селекции
обучающей выборки для задачи регрессии»*, training-sample selection for regression — as a
library, the `eps-cis` command line, a desktop GUI and a portable Windows executable. From a
sample E₀ with a quantitative target y, ε-CIS moves objects to **R — selected (removed)** — and
leaves **D = E₀ \ R — the reduced sample**. The Excel file
`ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx`, the six-object example (kept locally in
`resources/`, not in the repository), is the executable specification. The article:
*Compactness-Based Instance Selection for Nearest-Neighbour Regression: Graph-Theoretic Analysis
and Benchmark Evaluation*; `exports/revision/` and `exports/revision2/` hold every table, figure
and number of its two revision rounds.

**What to expect.** ε-CIS is a selection procedure with a proven structure and a fast selection. Its
accuracy is competitive, not superior. On 16 public datasets with one neighbour, D keeps a median of
71 % of the training objects at a median error of 1.012 times that of all of them (95 % interval
0.984 to 1.124). No significant difference to any of eight established methods was found there; with
five neighbours three of them are significantly better. The procedure has a known weak point: it can
thin a part of the target range. On four of the datasets (Auto-MPG, Automobile, Hall-of-Fame,
Penguins) random subsets of the same size predict as well as D
([the results](exports/revision2/REVISION2_REPORT.md)).

> **Windows app, no Python needed:** download `eps-cis-gui-<version>-windows.zip` from the
> [latest release](https://github.com/ktuhtabayev/eps-cis/releases/latest), unpack it and start
> `eps-cis-gui.exe`.

```text
ε       = (min y + max y)/p,  p an integer ≥ 2 (default 10)
Step 0  x′ = (x − min)/(max − min);  ρ by dataset type: Zhuravlev (heterogeneous), Euclidean
        (quantitative), Hamming (nominal);  rounded to 10 decimals
Step 1  g(Sᵢ) = |{Sⱼ : |yᵢ − yⱼ| < ε}| · r(Sᵢ) = distance to the farthest of them · priority 1/r
Step 2  queue: objects of D with r > 0, r ↑, ties by index      Step 3  Sᵢ = the first
Step 4  L = {Sⱼ ∈ D : ρ(Sⱼ, Sᵢ) < r(Sⱼ), g(Sⱼ) > 1}
Step 5a |L| = 1 → Sᵢ to R      Step 5b  |L| > 1 → r(Sᵢ) ← −r(Sᵢ); g(Sⱼ) − 1, g(Sⱼ) = 1 → Sⱼ to R
Step 6  repeat while D holds an object with r > 0      Step 7  R, D = E₀ \ R
```

> [!WARNING]
> **The definition leaves four points open; they are switches, and the default is the literal
> text.**
> - **A** — ε = (min y + max y)/p as printed, or (max y − min y)/p
> - **B** — does a blocked object (r < 0) still cover? (literal: no — the signed r is compared)
> - **C** — the sphere's boundary in L: ρ < r (literal) or ρ ≤ r
> - **T** — the order of equal r in Step 2 (default: the smaller index first)
>
> On all 333 penguins the 16 readings keep between 95 (literal) and 273 objects in R. Every
> non-literal reading is flagged (⚠). See [docs/DECISIONS.md](docs/DECISIONS.md) (ADR-003).

## Status

| Part | Content | State |
|---|---|---|
| Core | Step 0 (8 normalizers, 12 metrics), ε and Step 1 (g, r, 1/r), Steps 2–7 with a replayable trace, the readings A, B, C, T, the 18 cases, the hyperspheres, the 2-D map, k-NN regression, 8 baselines | ✓ |
| Data | the author's lab layout (read and written byte for byte), the regression set-up (target, class as feature), CSV/Excel tables, the six-object example's *Dataset* sheet, Parquet; 16 datasets with declared targets, all built in | ✓ |
| Configuration, services | typed configuration, runner, repeatable run folders, the 16 readings, the p sweep, R and D as training samples (in-sample and cross-validated, against random subsets and baselines), the article's material, validation against every computed sheet of the six-object example (11,474 checks on 20 sheets) | ✓ |
| Exports | CSV, JSON, Markdown, LaTeX, Excel (laid out like the six-object example), figures (PNG, SVG, PDF, GIF), HTML report, R and D as datasets | ✓ |
| Revision | `eps-cis revision`: 16 datasets × seeds 0–9 × 10-fold cross-validation, the variants 1111, 2111, 1211, 2211 × p ∈ {5, 10, 20, 40}, 8 baselines, k ∈ {1, 3, 5, 9}, random subsets, two ablations, run time and memory, the statistics; its tables, figures, `numbers.json` and report in `exports/revision/` | ✓ |
| Second round | `eps-cis revision2`: confidence intervals that allow for dependent folds, absolute errors per dataset, the source of every class label, the full cost, the tests in detail, ties, the failure mode and an exploratory remedy; `SUPPLEMENT.md`, tables, Figure 1, `numbers.json` and report in `exports/revision2/` | ✓ |
| Command line | `eps-cis run`, `spheres`, `readings`, `sweep`, `evaluate`, `validate`, `article`, `revision`, `revision2`, `runs`, `export`, `data`, `config`, `plugins`, `gui` | ✓ |
| Desktop | desktop GUI (PySide6) and a portable Windows executable that tests itself | ✓ |
| Documentation | MkDocs site: the algorithm, visualizations, every interface, validation, the evaluation, the article, extending, the decisions | ✓ |
| Quality | golden, unit, property-based and GUI tests, mypy strict, ruff, Windows CI (`eps-cis validate` where the six-object example is present), the independence check | ✓ |

## Quick start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
```

```powershell
.\.venv\Scripts\Activate.ps1
eps-cis run                            # the six-object example: R = {S₁, S₃, S₄}, D = {S₂, S₅, S₆}
eps-cis run penguins-333 --brief       # all 333 penguins: |R| = 95, |D| = 238
eps-cis readings                       # the 16 readings A, B, C, T
eps-cis evaluate penguins-333 --baselines all
eps-cis validate                       # every computed sheet of the six-object example: 11,474 checks
eps-cis article                        # every table, figure and number of the submitted article
eps-cis revision                       # the revision's experiments (see below)
eps-cis revision2                      # the second round, from the saved results of the first
eps-cis gui                            # the desktop application
```

From Python:

```python
from eps_cis.data import resolve_dataset
from eps_cis.services.experiment import run_experiment

run = run_experiment(dataset=resolve_dataset("default"))
run.result.selected  # array([0, 2, 3]) → R = {S₁, S₃, S₄}, selected (removed)
run.result.reduced  # array([1, 4, 5]) → D = {S₂, S₅, S₆}, the reduced sample
run.reduced_dataset  # D as a Dataset (write it with eps_cis.data.write_extended)
```

The numerical core on its own:

```python
import numpy as np
from eps_cis.core.algorithm import run_eps_cis
from eps_cis.core.distances import compute_distances

X = np.array(
    [
        [2, 39.7, 17.9, 193, 2, 1],
        [2, 40.2, 17.1, 193, 1, 1],
        [1, 45.2, 13.8, 215, 1, 3],
        [1, 46.9, 14.6, 222, 1, 3],
        [1, 48.8, 16.2, 222, 2, 3],
        [2, 45.2, 16.6, 191, 1, 2],
    ]
)
y = np.array([4250, 3400, 4750, 4875, 6000, 3250])
quantitative = np.array([False, True, True, True, False, False])
result = run_eps_cis(compute_distances(X, quantitative).matrix, y, p=10)
result.selected  # array([0, 2, 3])
```

## Reproduce the results of the article

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[analysis]"
.\.venv\Scripts\python.exe scripts\reproduce.py
```

The command downloads the six datasets that the repository does not hold (their licences do not
clearly allow redistribution; `scripts/fetch_datasets.py` rebuilds them from pinned sources and
checks every file by SHA-256, see [DATASETS.md](DATASETS.md)), then runs `eps-cis revision`: the
cross-validated grid (16 datasets × 10 seeds × 10 folds, three stages), the timing and the outputs
into `exports/revision/`.

The run is resumable and skips what is saved. `exports/revision/cache/` holds the grid cells of the
ten datasets in the repository and `exports/revision/timing/` the measured times, so a fresh clone
computes only the cells of the six downloaded datasets (about 4 CPU-hours, roughly an hour with 11
workers) and rebuilds the tables, figures and numbers in under a minute. From nothing (an empty
`exports/revision/`), the run took about 2.5 hours on the laptop that produced the results (Intel
Core i7-1255U, 10 cores / 12 threads, 8 GB RAM, Windows 11):

| Part | Wall-clock time |
|---|---|
| the grid, 11 worker processes (6.3 CPU-hours in all) | 1 h 45 min |
| the timing, one thread, nothing else running | 38 min |
| the tables, figures, numbers and report | under 1 min |

A worker needs up to 1.1 GB of memory on Credit-Data. With less free memory, use fewer workers
(`scripts\reproduce.py --workers 2`): the run takes longer and gives the same numbers; only the
measured times depend on the machine. Every output records the command, the git commit, the
source fingerprint, the package versions, the settings and the seeds
(`exports/revision/provenance.json`); `exports/revision/REVISION_REPORT.md` summarises the run.

The second round reads these results and adds its own in `exports/revision2/`:

```powershell
eps-cis revision2 -j 4                 # everything; resumable, skips what is saved
eps-cis revision2 --parts outputs      # only the tables, figures, numbers and the report
```

A clone holds everything that the command saved, so it only writes the outputs. From nothing it
repeats the folds of the first round and compares every value with it (15 minutes with 4 workers),
then measures the memory of each selection alone (7 minutes, one thread). The outputs need the
cells of all 16 datasets in `exports/revision/cache/`, so run `scripts\reproduce.py` first.
[REVISION2_REPORT.md](exports/revision2/REVISION2_REPORT.md) gives the results and
[SUPPLEMENT.md](exports/revision2/SUPPLEMENT.md) the numbered tables.

## Layout

```text
datasets/           default.csv/.dat = Penguins (6, 6, 3); Quantitative/, Heterogeneous/ — the
                    16 datasets (DATASETS.md; six of them come from scripts/fetch_datasets.py)
configs/            default (the six-object example), penguins-333 (the full version)
docs/               documentation, DECISIONS.md
exports/revision/   the revision's tables, figures, numbers.json, report, timing and grid cells
exports/revision2/  the second round: supplement, tables, figures, numbers.json, report
resources/          local only, not in Git: the six-object example, the guide (read-only)
src/eps_cis/
  core/             numerical core: normalizers, metrics, Step 0, ε, Steps 1–7, readings, cases,
                    hyperspheres, the 2-D map, k-NN regression, baselines
  config/ data/     typed configuration; datasets, loaders, writers, the folder, built-ins
  services/         runner, run folders, readings and the p sweep, the evaluation, the article,
                    validation against the six-object example
  export/ cli/ gui/ exports and figures; the eps-cis command; the desktop application
scripts/            the executable, the article's material, the documentation's images, the
                    download and preparation of the datasets not redistributed, the reproduction
tests/              golden, unit, property-based, GUI tests; the independence check
```

## Documentation

The documentation is a MkDocs site built from [docs/](docs/index.md) (`mkdocs serve`):
[the algorithm](docs/algorithm.md) · [visualizations](docs/visualizations.md) ·
[architecture](docs/architecture.md) · [configuration](docs/configuration.md) ·
[datasets](docs/datasets.md) · [command line](docs/cli.md) · [desktop application](docs/gui.md) ·
[validation](docs/validation.md) · [R and D as training samples](docs/evaluation.md) ·
[exporting](docs/exporting.md) · [the article](docs/article.md) · [extending](docs/extending.md) ·
[decisions](docs/DECISIONS.md) · [development](docs/development.md) · [changelog](CHANGELOG.md).

The procedure is defined step by step in [the algorithm](docs/algorithm.md).

## Cite

If you use ε-CIS, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows
it as "Cite this repository"):

> Tuhtabayev, K., Nuritdinov, N., Nabijonov, R., Mirsaidov, I. (2026). *ε-Compactness Instance
> Selection (ε-CIS)*, version 1.2.0. Zenodo. https://doi.org/10.5281/zenodo.25446122

The article it accompanies:

> Tuhtabayev, K., Nuritdinov, N., Nabijonov, R., Mirsaidov, I. *Compactness-Based Instance Selection
> for Nearest-Neighbour Regression: Graph-Theoretic Analysis and Benchmark Evaluation*. Manuscript, 2026.

Version 1.2.0, which adds the analyses of the second review round, is archived on Zenodo as
[10.5281/zenodo.25446122](https://doi.org/10.5281/zenodo.25446122); version 1.1.0, which adds CRDISA
as an eighth baseline, as [10.5281/zenodo.25158047](https://doi.org/10.5281/zenodo.25158047);
version 1.0.0, the release of the article's revision, as [10.5281/zenodo.25150155](https://doi.org/10.5281/zenodo.25150155);
[10.5281/zenodo.25150154](https://doi.org/10.5281/zenodo.25150154) always resolves to the latest
version.

## License

MIT — see [LICENSE](LICENSE); it covers the code. The data files keep the licences of their
sources: [DATASETS.md](DATASETS.md) gives the source, the licence, the preparation and the
citation of every dataset.
