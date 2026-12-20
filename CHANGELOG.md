# Changelog

All notable changes are recorded here, following [Keep a Changelog](https://keepachangelog.com/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.2.0] - 2026-12-20

ε-CIS is a selection procedure with a proven structure and a fast selection. Its accuracy is
competitive, not superior. This release adds analyses. It changes no number of releases 1.0.0 and
1.1.0.

### Added

- **`eps-cis revision2`**: the analyses of the second review round, in `exports/revision2/`. It reads
  the saved results of the first round and never writes them. It is resumable (ADR-040).
- **Confidence intervals**: corrected resampled t intervals per dataset, which allow for the
  dependence of repeated cross-validation; a bootstrap interval of the median ratio; the interval
  that belongs to every signed-rank test.
- **`SUPPLEMENT.md` and `SUPPLEMENT.tex`**: 32 numbered tables. They give MAE, RMSE, the share kept
  and the comparison with random subsets for every dataset, and the full cost: distances, selection
  and prediction, in time and memory.
- **The source of every class label** (`DATASETS.md`, ADR-042). Eight datasets are flagged, because
  their class may depend on the target. The comparison is repeated without the class.
- **Details of the tests**: Friedman with and without the tie correction, two-sided signed-rank tests
  with unadjusted and adjusted p, and three treatments of an empty training sample.
- **The failure mode**: ε-CIS can thin a part of the target range. On Auto-MPG, Automobile,
  Hall-of-Fame and Penguins random subsets of the same size are as good. An exploratory quota per
  target decile reduces the loss on three of them and does not remove it (ADR-041).
- **Checks of the theory** in all 16 variants: the candidate is always in L, no counter falls below
  1, and an idle object can be removed only under C = 2.
- Figure 1 at print size, `numbers.json`, `REVISION2_REPORT.md`, and the SHA-256 of every file of the
  first round with a test that compares them.

### Changed

- The article has a new title: "Compactness-Based Instance Selection for Nearest-Neighbour
  Regression: Graph-Theoretic Analysis and Benchmark Evaluation". The software keeps its name.
- The documentation no longer says that no class is derived from its target. The risk symbol of
  Automobile starts from the price (ADR-042).
- The build artifacts of the continuous integration are kept for 3 days. The release also holds
  `exports/revision2/` as a zip file.

## [1.1.0] - 2026-12-13

### Added

- **CRDISA** (Yin et al., Applied Sciences 16 (2026) 913), an eighth baseline, `crdisa`, from
  the equations of its paper (ADR-039): random halves of the training sample, experts that
  estimate the other half's targets, soft boundaries λ·σ and two majority votes (k = 9,
  λ = 2.5). A test checks it against a word-for-word version of the paper's equations. The
  revision's grid, timing, statistics, tables, figures and report include it (Reviewer 3,
  request 20).

### Changed

- The revision compares eleven methods (D of 1111 and 2111, eight baselines, T); the Wilcoxon
  tests are Holm-adjusted over 18 comparisons. Every cell of the grid is computed again on the new
  code; the numbers of the other methods are unchanged. The timing is measured again for every
  method.
- The submitted article's material (`eps-cis article`, the legacy setting) and the legacy setting
  rebuilt from the grid (Table S7) keep their seven baselines (`SUBMITTED`), so
  `exports/article/` and `legacy.seed0.*` do not change.
- SBNNR (Seyghaly et al., Future Internet 16 (2024) 422) is not implemented; ADR-039 and the
  revision report give the reasons.

## [1.0.0] - 2026-12-13

### Added

- **Tie rule** of the k-NN regression: `average` (default) predicts the mean target of every
  training object at the minimum distance (k = 1) or at distance ≤ d_k (k > 1); `index` is the
  rule of release 0.1.0. `eps-cis evaluate --tie-rule` (ADR-031).
- **Fallback**: an empty training sample, or a fold where ε is not positive, predicts from the
  whole training part; every event is counted and listed (ADR-032). The result of ε-CIS flags an
  empty D and names A, B, C and I₀.
- **Experimental option** `eps_cis.decrement: target-neighbours` for one ablation, flagged ⚠
  everywhere (ADR-034).
- **`eps-cis revision`**: the cross-validated grid of the revision (16 datasets, seeds 0–9, four
  variants × p ∈ {5, 10, 20, 40}, the seven baselines, k ∈ {1, 3, 5, 9}, random subsets, two
  ablations), resumable and parallel, with run time, memory and scalability measurements; the
  extra `analysis` (scipy, psutil) (ADR-035).
- Its outputs: the tables R1–R10 and S1–S9 (CSV, Markdown, LaTeX), the figures R1–R5 (PNG
  600 dpi, PDF), `numbers.json`, `provenance.json`, the tidy data and `REVISION_REPORT.md` with
  the manuscript update guide; the statistics across datasets (Friedman, Nemenyi, Wilcoxon with
  Holm) and per dataset over the seeds.
- A regression test that rebuilds the article's material with the legacy setting and compares
  every number with release 0.1.0.
- `DATASETS.md`: source, version, licence, target, class, preparation, m, |I| and |J| of every
  dataset, and the data statement; `scripts/fetch_datasets.py` downloads the six datasets whose
  licences do not clearly allow redistribution from pinned sources and rebuilds their files,
  checked by SHA-256 (ADR-036).
- `scripts/reproduce.py`: one command downloads the six datasets and runs `eps-cis revision`.
- `exports/revision/` is part of the repository: the revision's tables, figures, `numbers.json`,
  report and timing, and the grid cells of the ten datasets the repository holds (ADR-038).
- `CITATION.cff` and `.zenodo.json`: the four authors with their ORCIDs and affiliations.
- Tests of every `eps-cis validate` checker on the built-in six objects, without the example's
  file.

### Changed

- The divisor of ε is called **p** everywhere (configuration, CLI, GUI, tables, figures); the
  configuration key `k` and the CLI option `-k` remain aliases (ADR-033).
- The error for ε ≤ 0 names the failed condition: min y + max y > 0 under A = 1, a target that is
  not constant under A = 2.
- Neutral wording: the texts call ε-CIS "the procedure" or "the definition", and its Excel
  specification "the six-object example". The names follow: `eps_cis.services.example`, the
  format `eps-cis-example`, `Readings.example_code`, `eps-cis validate --example` (`-e`), the
  Excel export `tables.xlsx`. The tests that need the local `resources/` files are marked
  `resources` and skipped without them (ADR-037).
- The repository on GitHub is public and the same as the local project. `resources/`, the six
  fetched datasets, their built-in copies and their grid cells stay out of Git, and were removed
  from the history before it was published; release 0.1.0 is withdrawn (ADR-038).
- CI runs `eps-cis validate` only where the six-object example is present, downloads the six
  datasets with `scripts/fetch_datasets.py` before the tests (never for the executable), and
  every release carries a zip of `exports/revision/` besides the Windows executable.

### Fixed

- `REVISION_REPORT.md` counts the grid's wall-clock time over the runs on the cells' code only,
  including a run stopped before its end.

## [0.1.0] - 2026-11-28

The first release: ε-Compactness Instance Selection (ε-CIS) validated against its six-object example, with
the evaluation, the article's material, the command line, the desktop application and the
portable executable.

### Added

- **Core**: Step 0 (8 normalizers; 12 metrics, the metric chosen by dataset type), ε and Step 1
  (g, r, 1/r), Steps 2–7 with a replayable trace, the readings A, B, C, T (16 codes, the literal
  one by default, every other flagged ⚠), the 18 cases, the hyperspheres, the 2-D map (classical
  MDS oriented by y), k-NN regression, plug-in registries (ADR-003 … ADR-013, ADR-022, ADR-023).
- **Baselines**: RegENN, RegCNN, DiscENN, DROP2-RE, DROP3-RE, DROP2-RT, DROP3-RT (ADR-030).
- **Data**: the regression set-up (a declared target, the class as a feature), the author's lab
  layout read and written byte for byte (both `.dat` dialects), CSV/Excel tables, Parquet, the
  six-object example's *Dataset* sheet; the default Penguins (6, 6, 3) and 16 datasets with declared targets,
  all built into the package (ADR-002, ADR-008, ADR-009).
- **Configuration and services**: typed configuration with a canonical hash, repeatable run
  folders, the 16 readings, the k sweep, R and D as training samples (in-sample and
  cross-validated, against random subsets and the baselines), dataset summaries (ADR-018, ADR-019,
  ADR-028).
- **Validation**: `eps-cis validate` rebuilds every computed sheet of the six-object example — 11,474 checks
  on 20 sheets, all passing, complete coverage of the formula cells — and the worked example of
  the step-by-step guide is a golden test, reproduced exactly (ADR-001).
- **Exports**: CSV, JSON, Markdown, LaTeX, Excel laid out like the six-object example, figures (PNG, SVG,
  PDF, GIF), an HTML report, R and D as datasets (ADR-020, ADR-021).
- **The article's material**: `eps-cis article` writes 12 tables, 8 figures and `numbers.json`
  into `exports/article/`, byte-identical from run to run (ADR-029).
- **Command line** `eps-cis`: run, spheres, readings, sweep, evaluate, validate, article, runs,
  export, data, config, plugins, gui (ADR-024).
- **Desktop application** (PySide6) in seven pages with the hypersphere explorer and a self-test
  (ADR-025); the **portable Windows executable** with the offline documentation (ADR-026).
- **Documentation**: the MkDocs site, the decisions, this changelog (ADR-027).
- **Quality**: golden, unit, property-based and GUI tests (coverage ≥ 90 %), mypy strict, ruff,
  pre-commit, a Windows CI that also runs `eps-cis validate` and builds the executable; the
  independence check of every file, output and commit message (ADR-014, ADR-016).
