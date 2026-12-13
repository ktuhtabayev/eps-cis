# ε-CIS — ε-Compactness Instance Selection

ε-CIS reduces the training set of a nearest-neighbour regression model. Every object of a sample
E₀ gets a compactness radius in the target; the objects whose sphere is redundant are moved to the
set **R** ("selected (removed)"), and the procedure leaves the **reduced sample D = E₀ \ R**. The
divisor p of the threshold ε = (min y + max y) / p is its only parameter.

This repository holds the Python package (library, command line `eps-cis`, desktop application
`eps-cis-gui`) and every result of the article *Compactness-Radius Training Set Reduction for
Nearest-Neighbour Regression on Heterogeneous Data*: the cross-validated experiments on sixteen
public datasets, the seven established instance-selection methods it is compared with, random
subsets of equal size, run times, memory and the statistical tests. `exports/revision/` holds the
tables, figures, `numbers.json` and the report of the run that produced the article's numbers.

## Install

Windows, Python 3.11–3.13 (the results were computed with Python 3.12):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[analysis]"      # add ,gui for the desktop application, ,dev for the tests
```

## Reproduce every result of the article

```powershell
python scripts/reproduce.py
```

The command downloads the six datasets that the repository does not hold (their licences do not
clearly allow redistribution; `scripts/fetch_datasets.py` rebuilds them from pinned sources and
checks every file by SHA-256, see [DATASETS.md](DATASETS.md)), then runs `eps-cis revision`: the
cross-validated grid (16 datasets × 10 seeds × 10 folds, three stages), the timing and the outputs
into `exports/revision/`.

Expected run time: about 2.5 hours on the laptop that produced the results (Intel Core i7-1255U,
10 cores / 12 threads, 8 GB RAM, Windows 11):

| Part | Wall-clock time |
|---|---|
| the grid, 11 worker processes (6.3 CPU-hours in all) | 1 h 45 min |
| the timing, one thread, nothing else running | 38 min |
| the tables, figures, numbers and report | under 1 min |

A worker needs up to 1.1 GB of memory on Credit-Data. With less free memory, use fewer workers
(`python scripts/reproduce.py --workers 2`): the run takes longer and gives the same numbers;
only the measured times depend on the machine.

The grid is resumable: a second run skips every cell already saved, so `eps-cis revision --parts
outputs` rebuilds the tables, figures and numbers from the saved cells in `exports/revision/cache/`
in under a minute. Every output records the command, the git commit, the source fingerprint, the
package versions, the settings and the seeds (`exports/revision/provenance.json`).

## Use

```powershell
eps-cis run                          # the six-object example: R = {S₁, S₃, S₄}, D = {S₂, S₅, S₆}
eps-cis run penguins-333 --brief     # all 333 penguins
eps-cis evaluate cats-144 --baselines all
eps-cis gui                          # the desktop application (extra gui)
```

```python
from eps_cis.data import resolve_dataset
from eps_cis.services.experiment import run_experiment

run = run_experiment(dataset=resolve_dataset("penguins-333"))
print(run.result.selected, run.result.reduced)
```

The documentation is in [docs/](docs/index.md): the algorithm, the datasets, every interface, the
evaluation, the revision's experiments and the decisions behind them
([docs/DECISIONS.md](docs/DECISIONS.md)).

## Data

All sixteen datasets are public, anonymised benchmark data; no new data were collected.
[DATASETS.md](DATASETS.md) gives the source, version, licence, target, class and preparation of
each. The repository holds ten of them; the six others are prepared by `scripts/fetch_datasets.py`.

## Cite

If you use ε-CIS, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub shows
it as "Cite this repository"):

> Tuhtabayev, K., Nuritdinov, N., Nabijonov, R., Mirsaidov, I. (2026). *ε-Compactness Instance
> Selection (ε-CIS)*, version 1.0.0. Zenodo (the DOI is added with the archived release).

## License

The code is under the MIT License ([LICENSE](LICENSE)). The dataset files keep the licences of
their sources ([DATASETS.md](DATASETS.md)).
