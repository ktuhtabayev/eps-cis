# ε-CIS — ε-Compactness Instance Selection

Python implementation of **ε-Compactness Instance Selection (ε-CIS)** — *«Алгоритм селекции
обучающей выборки для задачи регрессии»*, training-sample selection for regression — as a
library, the `eps-cis` command line, a desktop GUI and a portable Windows executable. From a
sample E₀ with a quantitative target y, ε-CIS moves objects to **R — selected (removed)** — and
leaves **D = E₀ \ R — the reduced sample**. The Excel file
`ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx` is the executable specification. The planned
article: *Compactness-Radius Training Set Reduction for Regression*.

```text
ε       = (min y + max y)/k,  k an integer ≥ 2 (default 10)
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
> - **A** — ε = (min y + max y)/k as printed, or (max y − min y)/k
> - **B** — does a blocked object (r < 0) still cover? (literal: no — the signed r is compared)
> - **C** — the sphere's boundary in L: ρ < r (literal) or ρ ≤ r
> - **T** — the order of equal r in Step 2 (default: the smaller index first)
>
> On all 333 penguins the 16 readings keep between 95 (literal) and 273 objects in R. Every
> non-literal reading is flagged (⚠). See [docs/DECISIONS.md](docs/DECISIONS.md) (ADR-003).

## Status

| Part | Content | State |
|---|---|---|
| Core | Step 0 (8 normalizers, 12 metrics), ε and Step 1 (g, r, 1/r), Steps 2–7 with a replayable trace, the readings A, B, C, T, the 18 cases, the hyperspheres, the 2-D map, k-NN regression, 7 baselines | ✓ |
| Data | the author's lab layout (read and written byte for byte), the regression set-up (target, class as feature), CSV/Excel tables, the six-object example's *Dataset* sheet, Parquet; 16 datasets with declared targets, all built in | ✓ |
| Configuration, services | typed configuration, runner, repeatable run folders, the 16 readings, the k sweep, R and D as training samples (in-sample and cross-validated, against random subsets and baselines), the article's material, validation against every computed sheet of the six-object example (11,474 checks on 20 sheets) | ✓ |
| Exports | CSV, JSON, Markdown, LaTeX, Excel (laid out like the six-object example), figures (PNG, SVG, PDF, GIF), HTML report, R and D as datasets | ✓ |
| Command line | `eps-cis run`, `spheres`, `readings`, `sweep`, `evaluate`, `validate`, `article`, `runs`, `export`, `data`, `config`, `plugins`, `gui` | ✓ |
| Desktop | desktop GUI (PySide6) and a portable Windows executable that tests itself | ✓ |
| Documentation | MkDocs site: the algorithm, visualizations, every interface, validation, the evaluation, the article, extending, the decisions | ✓ |
| Quality | golden, unit, property-based and GUI tests, mypy strict, ruff, Windows CI with `eps-cis validate`, the independence check | ✓ |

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
eps-cis article                        # every table, figure and number of the article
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
result = run_eps_cis(compute_distances(X, quantitative).matrix, y, k=10)
result.selected  # array([0, 2, 3])
```

## Layout

```text
datasets/           default.csv/.dat = Penguins (6, 6, 3); Quantitative/, Heterogeneous/ — the
                    16 datasets (DATASETS.md; six of them come from scripts/fetch_datasets.py)
configs/            default (the six-object example), penguins-333 (the full version)
docs/               documentation, DECISIONS.md
resources/          the six-object example and the title note (read-only)
src/eps_cis/
  core/             numerical core: normalizers, metrics, Step 0, ε, Steps 1–7, readings, cases,
                    hyperspheres, the 2-D map, k-NN regression, baselines
  config/ data/     typed configuration; datasets, loaders, writers, the folder, built-ins
  services/         runner, run folders, readings and the k sweep, the evaluation, the article,
                    validation against the six-object example
  export/ cli/ gui/ exports and figures; the eps-cis command; the desktop application
scripts/            the executable, the article's material, the documentation's images, the
                    download and preparation of the datasets not redistributed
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

## License

MIT — see [LICENSE](LICENSE); it covers the code. The data files keep the licences of their
sources: [DATASETS.md](DATASETS.md) gives the source, the licence, the preparation and the
citation of every dataset.
