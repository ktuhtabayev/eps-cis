# Changelog

All notable changes are recorded here, following [Keep a Changelog](https://keepachangelog.com/)
and [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-11-28

The first release: ε-Compactness Instance Selection (ε-CIS) validated against its workbook, with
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
  workbook's *Dataset* sheet; the default Penguins (6, 6, 3) and 16 datasets with declared targets,
  all built into the package (ADR-002, ADR-008, ADR-009).
- **Configuration and services**: typed configuration with a canonical hash, repeatable run
  folders, the 16 readings, the k sweep, R and D as training samples (in-sample and
  cross-validated, against random subsets and the baselines), dataset summaries (ADR-018, ADR-019,
  ADR-028).
- **Validation**: `eps-cis validate` rebuilds every computed sheet of the workbook — 11,474 checks
  on 20 sheets, all passing, complete coverage of the formula cells — and the worked example of
  the step-by-step guide is a golden test, reproduced exactly (ADR-001).
- **Exports**: CSV, JSON, Markdown, LaTeX, Excel laid out like the workbook, figures (PNG, SVG,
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
