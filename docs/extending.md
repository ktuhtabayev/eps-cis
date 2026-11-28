# Extending

Normalizers, metrics, dataset formats, export formats and baselines are plug-ins chosen by name
from a `Registry` (ADR-012). A plug-in may declare a parameter type — a frozen pydantic dataclass —
which validates a configuration's `params` and builds the plug-in's form in the desktop
application.

## A metric

```python
import numpy as np
from eps_cis.core.metrics import METRICS, round_distances, traits


@METRICS.register("squared-euclidean", summary="Σ_{j∈I} (x′ⱼ − y′ⱼ)²")
@traits(domain="quantitative")
def squared_euclidean(A, B, quantitative, decimals, params=None, /):
    total = np.zeros((A.shape[0], B.shape[0]))
    for j in range(A.shape[1]):
        total += np.square(A[:, j, None] - B[None, :, j])
    return round_distances(total, decimals)
```

A metric receives the unified values of the selected features and returns distances rounded to
`decimals`; `traits` declares its domain (`any`, `quantitative`, `nominal`), an optional fit step
on the objects run and a parameter check. It never sees the target.

## A normalizer

A normalizer `(X, quantitative, params) -> Scaling` estimates offsets and scales on the objects run
(`eps_cis.core.normalizers`); nominal codes are never changed.

## A dataset format, an export format, a baseline

| Registry | Signature |
|---|---|
| `eps_cis.data.LOADERS` | `(path, LoadOptions) -> Dataset` |
| `eps_cis.export.EXPORTERS` | `(Bundle, folder) -> list[Path]` |
| `eps_cis.core.baselines.BASELINES` | `(rho, y, params) -> indices kept` |

## From another package

Register through entry points in the other package's `pyproject.toml`:

```toml
[project.entry-points."eps_cis.metrics"]
squared-euclidean = "my_package.metrics:squared_euclidean"
```

`Registry.load_entry_points()` adds them (groups `eps_cis.metrics`, `eps_cis.normalizers`,
`eps_cis.exporters`, `eps_cis.baselines`).

## A dataset

Drop the `.csv`/`.dat` pair and its `ReadMe.txt` into `datasets/<Type>/<Family>/` and declare its
target in `eps_cis.data.targets.TARGETS` (the 1-based feature, its name, label and unit);
`eps-cis data check` verifies it.
