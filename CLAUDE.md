# eps-cis — project memory for Claude Code

Python implementation (library + CLI + desktop GUI + portable Windows executable) of
ε-Compactness Instance Selection (ε-CIS) — «Алгоритм селекции обучающей выборки для задачи
регрессии» — training-sample selection for regression: from a sample E₀ with a quantitative
target y it moves the objects whose compactness sphere in the target is redundant to the set R
(«селектированных объектов», `result.selected`) and leaves the reduced sample D = E₀ \ R
(«результирующая сокращенная выборка», `result.reduced`). Use "ε-Compactness Instance Selection
(ε-CIS)" as its full title in the documentation and code; the planned article is "Compactness-Radius
Training Set Reduction for Regression".

Start here: `README.md`, `docs/algorithm.md`, `docs/DECISIONS.md` (authoritative decisions).

Non-negotiables (details in docs/DECISIONS.md):
- **Independence first (ADR-016, ADR-037).** ε-CIS is our own procedure. No file of the project
  and no commit message may name another project, its paths or the number of the problem, or say
  that anything was taken from elsewhere. Use neutral wording: "the procedure" or "the definition"
  (or the title «Алгоритм селекции обучающей выборки для задачи регрессии»), never "the problem
  statement"; the Excel specification is "the six-object example". ADRs give their own reasons.
  The terms are kept encoded in `tests/test_independence.py`, which searches the working tree, the
  generated outputs and every commit message; it must stay green.
- **The revised manuscript relies on `exports/revision/` (ADR-035).** Every number in it comes
  from `eps-cis revision` (`numbers.json`, the tables, the figures, `REVISION_REPORT.md`); anything
  that would change those numbers is asked of the author first. The submitted article's material,
  `exports/article/` from `eps-cis article`, stays as it was (ADR-029; the legacy setting
  reproduces it, `tests/golden/test_legacy.py`). Generated files are never edited by hand.
- **The public repository** (github.com/ktuhtabayev/eps-cis) is built only from the allow-list
  export (`publish/`), never from this folder: it never contains CLAUDE.md, `.claude/`,
  AGENTS.md, `.github/copilot-instructions.md`, `.junie/`, `.codex/`, `.cursor/` or any similar
  file, nor `resources/`, `publish/`, `exports/article/`, the six fetched datasets or their
  built-in copies. To update it, rebuild the export (`python publish/export_public.py`), check it,
  and commit and push from `D:\PhD\CODING\eps-cis-public`. AI-tool wording may stay in local
  files; the export removes it, and its search must find nothing.
- Specification = the six-object example,
  `resources/Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx`; `eps-cis validate` must
  reproduce every computed sheet (tolerance 1e-9). The step-by-step guide
  (`resources/Interpretation/…docx`) is the second oracle: its worked example (7 objects, the
  literal reading, the eight readings A B C and T = 2) is `tests/golden/test_guide.py`.
- Default = the literal reading (A = B = C = T = 1), p = 10, min–max over the objects run,
  `distance.metric: auto` — Zhuravlev on heterogeneous data, Euclidean on quantitative data (the
  definition's choice), Hamming on nominal data. The open points A, B, C, T are switches; every
  non-literal reading is flagged (⚠) in the configuration header, the CLI, the GUI and every export.
- The threshold divisor is called **p** (ADR-033; the key `k` and the option `-k` are aliases; k
  is the number of neighbours of the k-NN regression): an integer ≥ 2 (default 10), read from the
  configuration only — never hard-coded elsewhere; ε is computed from y of the objects run and must
  be > 0, otherwise a usage error.
- Regression set-up (ADR-008): a dataset = a lab file + a declared target (a quantitative feature,
  1-based); y is never a feature and never rescaled; the file's class column is a nominal feature by
  default (`class_as_feature: true`); the dataset type is decided after the target is taken out and
  the class added.
- Names of the sets (ADR-005): R = `result.selected` («селектированных объектов», "selected
  (removed)"), D = E₀ \ R = `result.reduced` ("reduced sample"); both are shown everywhere — the
  article decides which one is the training sample.
- Distances rounded to 10 decimals; the queue holds the objects of D with r > 0, ordered by r ↑ and
  ties by reading T (default: smaller index); Sᵢ is always in its own L, so |L| ≥ 1.
- `datasets/default.*` = rows 134, 135, 223, 242, 260, 322 of Penguins (333, 6, 3), target x₅
  (body mass), byte for byte; dataset files are written in the author's exact .csv/.dat conventions.
- Never modify `resources/`. `resources/Problem Statement/`, `resources/Articles/` and
  `resources/AI Agent/` stay out of Git.
- The core performs no I/O; the GUI computes nothing; CLI and GUI share the services.
- Record decisions in `docs/DECISIONS.md`; ask the author before changing anything that alters
  numerical results.
- Quality gates: ruff, ruff format, mypy strict, pytest (coverage ≥ 90 %); Windows only; Python
  3.12 `.venv`; Conventional Commits.
