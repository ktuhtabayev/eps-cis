# Architecture

## Layers

The numerical core is pure and deterministic; everything that touches files, users or screens sits
above it. The command line and the desktop application call the same services.

```mermaid
flowchart TB
    subgraph interfaces["Interfaces"]
        api["Python API"]
        cli["CLI · eps-cis (typer)"]
        gui["GUI · PySide6 (+ portable .exe)"]
    end
    subgraph services["Application services"]
        runner["experiment runner"]
        runs["run folders · manifests"]
        analysis["16 readings · k sweep · evaluation · article"]
        validate["validation against the six-object example"]
        export["exporters"]
    end
    subgraph core["Numerical core (numpy, no I/O)"]
        direction LR
        pipe["normalizers → metrics → ε and Step 1 (g, r, 1/r) → Steps 2–7 → cases · hyperspheres · map · k-NN"]
    end
    config["config (pydantic)"]
    data["data · schema · loaders · writers · catalogue"]
    interfaces --> services --> core
    services --> data
    services --> config
    core -. "plug-ins" .- registry["registries"]
```

| Package | Role |
|---|---|
| `eps_cis.core` | normalizers, metrics, Step 0 (also for objects outside E₀), sorted neighbours, ε and Step 1, Steps 2–7 with a replayable trace, the readings, the 18 cases, the hyperspheres, the 2-D map, k-NN regression, the baselines, plug-in registries |
| `eps_cis.config` | typed configuration (pydantic v2), the preset, YAML/TOML/JSON, the canonical hash |
| `eps_cis.data` | the lab table and the regression dataset, loaders, writers, the dataset folder and its targets, built-in datasets |
| `eps_cis.services` | the runner, run folders, the readings and the k sweep, the evaluation, dataset summaries, the article's material, the validation against the six-object example |
| `eps_cis.export` | the table model, CSV/JSON/Markdown/LaTeX, Excel, figures, HTML, colours |
| `eps_cis.cli` | the `eps-cis` command |
| `eps_cis.gui` | the desktop application (optional extra `[gui]`) |

The core imports only numpy, pydantic and the standard library; it never reads a file (a test
checks its imports).

## The trace

`run_steps` records per iteration only what changes — the selected object, L, the decision, the
lowered counters, the removals — so memory stays linear in m per iteration.
`EpsCISResult.state_after(t)` replays the records into the full state of any iteration (in D,
g, signed r), `queue_before(t)` gives the queue of Step 2, and `counter_history`,
`radius_history` and `membership_history` the state after every iteration — the blocks of the
sheets *ε-CIS Iterations* and *ε-CIS Trace*.

## Exports and the GUI share one model

```mermaid
flowchart LR
    R["ExperimentResult"] --> T["export.tables<br/>(plain tables with marks)"]
    R --> F["export.figures<br/>(draw_* on axes)"]
    T --> C["csv · json · markdown · latex"]
    T --> X["xlsx (sheets like the six-object example)"]
    T --> H["html report"]
    F --> H
    F --> P["png · svg · pdf"]
    T --> G["GUI table models · console tables"]
    F --> G2["GUI figure canvas · hypersphere explorer"]
```

A cell carries a *mark* — what it means (R, D, Sᵢ, a member of L, a lowered counter, ε-close …) —
and a column header the kind of quantity it holds; `export.theme` gives every mark its colours
(ADR-021).

## The six-object example's provisional names

The six-object example's *Overview* names provisional functions of a planned package; the package keeps its
own layout (ADR-001). Where each of them lives:

| Provisional name (six-object example) | Package |
|---|---|
| `data.load_csv(path)`, `data.as_regression(objs, types, target=5)` | `eps_cis.data.read_lab`, `eps_cis.data.as_regression`, `eps_cis.data.load_dataset` |
| `metric.scale_params`, `metric.unify` | `eps_cis.core.normalizers` (`minmax`, `Scaling.transform`) |
| `metric.zhuravlev`, `metric.distance_matrix` | `eps_cis.core.metrics.zhuravlev`, `eps_cis.core.distances.compute_distances` |
| `core.epsilon(y, k, A)` | `eps_cis.core.characteristics.epsilon` |
| `core.characteristics(D, y, ε)` | `eps_cis.core.characteristics.compute_characteristics` |
| `core.run(D, y, ε, B, C)` (and its R, D) | `eps_cis.core.algorithm.run_eps_cis`, `run_steps` (`result.selected`, `result.reduced`) |
| `cases.detect(result, D, y)` | `eps_cis.core.cases.detect_cases` |
| the golden values of *Validation* | `tests/golden/test_example.py`, `eps_cis.services.validation` |

## Extension points

| Kind | Default | Built in |
|---|---|---|
| normalizers | min–max over the objects run | none, z-score, robust, max-abs, decimal scaling, rank, unit length |
| metrics | by dataset type (`auto`) | Zhuravlev, weighted Zhuravlev, HEOM, Gower; Manhattan, Euclidean, Chebyshev, Minkowski, Canberra, cosine, Mahalanobis; Hamming |
| dataset formats | detected from the file | lab `.csv`/`.dat`, the six-object example's *Dataset* sheet, CSV and Excel tables, Parquet |
| export formats | all | CSV, JSON, Markdown, LaTeX, Excel, figures, HTML, datasets |
| baselines | — | the established instance-selection methods for regression (ADR-030) |

Plug-ins register in a `Registry`; external packages add them through the entry-point groups
`eps_cis.<kind>` ([Extending](extending.md)).
