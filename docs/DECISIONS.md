# Architecture and method decisions (ADR log)

Every decision that shapes the method, the numbers or the architecture is recorded here with its
own reasons; anything that changes numerical results is asked of the author before it is changed
(CLAUDE.md).

Status values: *accepted*, *proposed* (waiting for the author), *superseded by ADR-n*.

!!! warning "Four points of the definition are open"
    The formula of ε (A), whether a blocked object keeps covering (B), the boundary of the sphere in
    L (C) and the order of equal r (T) are switches. The default is the literal text, which
    reproduces the six-object example (ADR-003).

---

## ADR-001 — The six-object example is the specification

*Accepted, 2026-11-28.*

- `resources/Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx` (22 sheets, 10,792
  formulas, cached values present) specifies every computation. Its cached cell values are
  acceptance tests (tolerance 1e-9): `eps-cis validate` reads the six-object example's inputs (the source rows
  of *Dataset*, k and the readings on *Parameters*) and reproduces every computed sheet —
  *Parameters*, *Dataset*, *Normalized Dataset*, *Zhuravlev Distances*, *Sorted Neighbors*,
  *ε-CIS Characteristics*, *Hyperspheres (Step 1)*, *Priority Queue*, *ε-CIS Iterations*,
  *Hyperspheres (Iterations)*, *ε-CIS Trace*, *Case Checklist*, *Output (R and D)*, *Charts*,
  *Readings (Switches)*, *Full Dataset Run (333)*, *Validation* and *Hypersphere Data*. Every
  sheet is rebuilt cell by cell at the six-object example's own coordinates, with its own text and rounding,
  and the comparison is complete: a formula cell the package does not rebuild is itself a failed
  check. **11,474 checks on 20 sheets, all passing** (2026-11-28); with the reading 1211 instead
  of the six-object example's, hundreds of them fail, so the comparison is not lenient.
- Two sheets are compared only in part. *Object Selection* records a random search over the 333
  objects; the search cannot be recomputed, so only its live table of the chosen objects is
  checked. *Hypersphere Data* and columns J–M of *Charts* hold `#N/A` on purpose (it hides a chart
  point); such a cell is compared as "point absent".
- The six-object example's *Overview* names provisional functions (`data.load_csv`, `core.run`, …); the
  package keeps its own layout and `docs/architecture.md` maps every provisional name to the
  function that does the work. The six-object example itself is never edited.
- The step-by-step guide `resources/Interpretation/ε-CIS Algorithm – Step-by-Step Guide with a
  Worked Example - Opus 5.5.docx` (added by the author during the build) is the second oracle. Its
  worked example — seven penguins, bill and flipper length (quantitative), island and sex
  (nominal), y = body mass, k = 10, ε = 800 g — gives every intermediate number: the rescaled
  features, the distances, g, r and 1/r, the queue, the four rounds with L and their step, the
  counters after every round, R = {S₅, S₆, S₇} and D = {S₁, S₂, S₃, S₄}, the eight readings A B C
  and the reading T = 2. `tests/golden/test_guide.py` asserts all of them; the package reproduces
  the guide exactly. Property-based tests of the invariants (Sᵢ ∈ L; every iteration removes or
  blocks Sᵢ; at most m iterations; every object of D with r > 0 has g ≥ 2; R ∩ D = ∅ and
  R ∪ D = E₀) cover random samples.
- `resources/` is never modified. Every file equals the author's copy byte for byte (SHA-256,
  checked 2026-11-28):

  | File | SHA-256 |
  |---|---|
  | `Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx` | `b407882cd54b4701e11b9f49d536f295f90706cd7ed7da39d2cfb5ee0593f52a` |
  | `ε-CIS - Article Title and Code Name.txt` | `91f6901d3cbff0174782d1bc0d69088038eacab6b96547aa29686b04c6a0e333` |
  | `Interpretation/ε-CIS Algorithm – Step-by-Step Guide with a Worked Example - Opus 5.5.docx` | `ff1a4afa454e1b3aa810f2c858eac728f99e957a8c26718e4ab3ff2409522016` |
  | `AI Agent/Claude Code CLI build prompt (ε-CIS).md` | `72225c67daca583cd7401c2b00ed0c1051e6f9e688124900bf104dcc778f71e4` |

  A test keeps the committed files at these hashes.

## ADR-002 — Defaults are the six-object example's settings

*Accepted, 2026-11-28.*

The default dataset is the sub-dataset Penguins (6, 6) of the six-object example — the six objects
of its *Dataset* sheet (the author asked for the example's small sub-dataset as the default and for
the full version as well); the full version, all 333 objects of Penguins (333, 6, 3), is run beside it
(`configs/penguins-333.yaml`, the *Full Dataset Run (333)* checks, the article material).
k = 10, the literal reading A = B = C = T = 1 (ε = (min y + max y)/k), min–max scaling of the
quantitative features over the objects run, the metric chosen by the dataset type (Zhuravlev on the
six-object example's heterogeneous data), distances rounded to 10 decimals. With these settings the package
reproduces the six-object example: ε = 925 g, R = {S₁, S₃, S₄}, D = {S₂, S₅, S₆}, 3 iterations, 18 of 18
cases.

## ADR-003 — The open points of the definition are typed switches

*Accepted, 2026-11-28.*

The text leaves four points open. Each is a typed switch; value 1 is the literal text and the
default:

- **A** `epsilon: sum | range` — ε = (min y + max y)/k as printed, or (max y − min y)/k. With "+"
  ε follows the level of y, not its spread (ADR-017).
- **B** `blocked_cover: dropped | kept` — Step 4 compares ρ(Sⱼ, Sᵢ) with the current, signed
  r(Sⱼ): an object blocked in Step 5b (r ← −r) never covers again (`dropped`); or with |r(Sⱼ)|
  (`kept`), so blocking only prevents re-selection, which is what Step 5b says it is for.
- **C** `boundary: strict | closed` — ρ(Sⱼ, Sᵢ) < r(Sⱼ) as printed, or ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ): the
  farthest ε-neighbour, which lies on the sphere, counts.
- **T** `tie: lower-index | higher-index` — the order of equal r in Step 2; the text has no rule.
  Equal radii are not rare: two objects that are each other's farthest ε-neighbour have the same r
  (S₂/S₆ and S₁/S₄ in the six-object example).

A reading is written as the code of A, B, C, T (`1211`), 16 readings in all. The six-object example's
*Readings (Switches)* sheet holds the 8 readings of A, B, C with T = 1. Every non-literal reading is
flagged (⚠) in the configuration header, the CLI, the GUI and every export.

## ADR-004 — One preset: *literal*

*Accepted, 2026-11-28.*

The definition gives no reference result that another reading would have to match, so the
package ships one preset, `literal` (A = B = C = T = 1, k = 10). Any other reading is a
configuration of the four switches and is flagged as such.

## ADR-005 — Names of the sets

*Accepted, 2026-11-28.*

The text names the sets three ways: Step 1 calls R «множество удаляемых объектов» (removed), the
goal and Step 7 call R the selected subset («сокращенное (селектированное) подмножество R»,
«множество R — селектированных объектов»), and Step 7 calls D = E₀ \ R «результирующая сокращенная
выборка» (the reduced sample). The project follows the six-object example and keeps both:

- in code `result.selected` — R, shown as "R · selected (removed)";
- in code `result.reduced` — D = E₀ \ R, shown as "D = E₀ \ R · reduced sample".

Both sets are shown in every table, report, figure and interface, and both are written as datasets.
Which of them is the training sample is for the article to decide; the evaluation (ADR-028) measures
both.

## ADR-006 — Indexing and notation

*Accepted, 2026-11-28.*

Objects and features are shown 1-based with subscript digits (S₁, x₆); code is 0-based. The
six-object example's own text is the format: sets print as {S₁, S₃} (∅ when empty), orders as
S₂ → S₆ → S₃, removals as `S₃ (5b), S₄ (5b)`, counter changes as `S₁: 4 → 3`; numbers in labels
use the six-object example's rounding (`TEXT(…, "0.00")`, halves up). The tests compare this text.

## ADR-007 — The parameter k

*Accepted, 2026-11-28.*

ε-CIS has one parameter, k, the divisor of ε: an integer ≥ 2 (the definition), default 10
(the six-object example's: it gives ε = 925 g on the six objects, so that they split into ε-close and ε-far
pairs). k lives in the configuration (`eps_cis.k`) and is passed down; no other module holds a
value of it. ε is computed from y of the objects run (the six objects in the six-object example; the training
folds in cross-validation). ε must be > 0 — a non-positive ε (e.g. min y + max y ≤ 0 under A = 1,
or a constant y under A = 2) is a usage error with a message that names the formula and the values.

## ADR-008 — Regression data conventions

*Accepted, 2026-11-28.*

- **Target.** A dataset is a lab file plus a declared target: a quantitative feature of the file,
  numbered 1-based as in its ReadMe (`target: 5` for body mass in Penguins). The target is taken out
  of X: it is never a feature, never rescaled, never part of ρ; it enters ε-CIS only through ε, g
  and r. A nominal or missing target is a usage error.
- **The class column.** The file's class becomes an ordinary nominal feature, appended after the
  remaining features (`class_as_feature: true`, the default: the six-object example's x₆ = species);
  `class_as_feature: false` drops it.
- **Feature numbering.** After the set-up the features are renumbered x₁ … xₙ in file order (the
  target removed, the class last), as the six-object example's *Dataset* sheet does.
- **Dataset type.** Quantitative, nominal or heterogeneous is decided from the features after the
  target is taken out and the class added, so the metric (ADR-013) sees the features it measures. A
  file of the `Quantitative/` folder with its class kept is therefore heterogeneous.

## ADR-009 — Datasets: folder, default dataset, formats

*Accepted, 2026-11-28 (author: «the 16 recommended plus the default»; «where a folder has several
files, copy only the recommended pair»).*

- **The default dataset.** `datasets/default.csv` and `default.dat` = objects 134, 135, 223, 242,
  260, 322 of Penguins (333, 6, 3), copied line for line from the author's files; only the first
  line becomes `6,6,3,,,,` / `6 6 3`. They equal the six-object example's *Dataset* sheet; the target is
  feature 5 (body_mass_g), the class (species) becomes x₆.
- **The folder.** `datasets/<Type>/<Family>/` holds the datasets the author confirmed, the
  recommended `.csv`/`.dat` pair of each family copied byte for byte (SHA-256 checked) with its
  `ReadMe.txt`; `<Type>` is the author's folder (the file's own type flags).
  `datasets/Datasets-Tree.txt` describes them in the author's style. The catalogue declares each
  dataset's target; `EPS_CIS_DATASETS` overrides the folder.
- **The choice.** Every `ReadMe.txt` of the author's folder was read and every candidate target
  checked in its file (type flag 1, distinct values, range, derived columns). A dataset qualifies
  when one quantitative feature is a measured outcome with many values, no feature is computed from
  it or it from them, and the class (kept as a feature) was not derived from it or from a removed
  column:

  | Dataset | Target (1-based) |
  |---|---|
  | Heterogeneous/Penguins (333, 6, 3) — the default's source | 5 body_mass_g |
  | Quantitative/Auto-MPG-Origin (392, 7, 3) | 1 mpg |
  | Heterogeneous/Automobile (159, 24, 6) | 24 price |
  | Quantitative/Cats (144, 2, 2) | 2 Hwt (heart weight) |
  | Quantitative/College-Private (777, 17, 2) | 8 Outstate (out-of-state tuition) |
  | Quantitative/Glass (214, 9, 6) | 1 RI (refractive index) |
  | Heterogeneous/German (1000, 20, 2) | 5 credit amount |
  | Heterogeneous/Hall-of-Fame (1320, 16, 3) | 4 Runs |
  | Heterogeneous/Heart-Disease — Heart Disease (270, 13, 2) | 8 thalach (maximum heart rate) |
  | Heterogeneous/Heart-Disease-Hungarian (261, 10, 2) | 8 thalach |
  | Heterogeneous/Irish-Education (438, 5, 3) | 2 DVRT (test score) |
  | Heterogeneous/Scat (91, 17, 3) | 11 Mass |
  | Heterogeneous/South-African-Heart (462, 9, 2) | 1 sbp (systolic blood pressure) |
  | Heterogeneous/Arrhythmia (420, 258, 12) | 7 Q-T interval |
  | Heterogeneous/Credit-Data (4037, 13, 2) | 12 Amount |
  | Heterogeneous/Contraceptive-Method (1425, 9, 3) | 4 children ever born |

  Leakage excluded other columns of these files as targets: in Hall-of-Fame the batting average and
  slugging are computed from hits, at-bats, doubles, triples and home runs; in Arrhythmia classes
  are defined by the heart rate and the QRS duration; in College-Private Accept and Enroll are
  sub-counts of Apps. Where a family has a version without duplicates (Credit-Data,
  Contraceptive-Method) that version is used. Not chosen: datasets whose class was derived from a
  removed numeric column (e.g. Birth-Weight), datasets whose features are computed from one another
  (Hypertension, Telco-Customer-Churn, Page-Blocks, …), the Nominal folder (no quantitative
  feature), files with undocumented columns, and weaker or very large candidates (Wine Quality,
  Vertebral-Column, Lending-Club with m = 9,857, …).
  *Note, 2026-12-20:* "the class was not derived from the target" is too strong for Automobile,
  whose risk symbol starts from the price, and not documented for some others. ADR-042 records the
  source of every class. The datasets and their targets stay.
- **Formats.** Extended `.csv`/`.dat` (the author's lab format), CSV and Excel tables, the
  six-object example's *Dataset* sheet and Parquet. The writer reproduces the author's `.csv` (CRLF, padded
  header, integral values without a point, trailing empty cell in the type row) and `.dat`
  conventions byte for byte; a test rewrites every file of the folder. The author's `.dat` files
  come in two dialects: the current one (LF, every value as a decimal, `193.0`) and an earlier one
  (CRLF, integral values without a point, `193`) used by German and Heart Disease. The reader
  accepts both, the checks compare each file with its own dialect, and every file the package
  writes (R, D, folds) uses the current one.
- **Built in.** The package carries copies of the folder's `.csv` files and the default dataset, so
  the executable works without the project.

## ADR-010 — Numerical conventions

*Accepted, 2026-11-28 (the y comparison: author, «yes»).*

- Distances are rounded to 10 decimals, the quantitative part first and then the sum, as on
  *Zhuravlev Distances*; mathematically equal distances and radii then tie exactly.
- r(Sᵢ) is the largest ρ over the ε-neighbours of Sᵢ (Sᵢ itself included, so r = 0 when g = 1);
  the farthest ε-neighbour shown is the ε-neighbour at distance r with the smallest index, as
  the six-object example's *Sorted Neighbors* marks it.
- The queue of Step 2 holds the objects of D with r > 0 by r ↑, equal r by reading T. An object
  with r = 0 never enters it (its 1/r does not exist); a blocked object (r < 0) is ignored, as the
  text says.
- Step 5b lowers the members of L \ {Sᵢ} in ascending index; the order cannot change the result,
  because every member is lowered once and a removal does not touch another counter.
- A quantitative feature without spread maps to 0 (every normalizer), as the six-object example's
  `IF(MAX = MIN, 0, …)`.
- The ε-closeness test |yᵢ − yⱼ| < ε compares both sides rounded to 10 decimals (author), so that
  a difference mathematically equal to ε is never ε-close by a rounding error; ε itself is reported
  unrounded. The six-object example's integer body masses are not affected.

## ADR-011 — Spelling of the metric: *Zhuravlev*

*Accepted, 2026-11-28.*

The six-object example writes *Zhuravlev*; the registry name is `zhuravlev`, with `zhuravlyov` and `juravlev`
as aliases.

## ADR-012 — Metrics and normalizers as plug-ins

*Accepted, 2026-11-28.*

Normalizers and metrics live in registries with typed parameters; a metric declares the features
it measures (quantitative, nominal or both), and `distance.features: auto` hands it that domain.
Step 0 is fitted on the objects run and can be applied to objects outside E₀ (a held-out fold).
No plug-in sees the target. External packages register plug-ins through the entry-point groups
`eps_cis.<kind>`.

## ADR-013 — The metric follows the dataset type

*Accepted, 2026-11-28.*

The definition: «используется метрика Журавлёва (для разнотипных данных) или евклидова
метрика (для количественных признаков)». `distance.metric: auto` (the default) takes the metric
from the dataset type (ADR-008): heterogeneous → `zhuravlev`, quantitative → `euclidean` on the
rescaled features, nominal → `hamming` (the definition is silent; Hamming is the nominal part of the
Zhuravlev metric). The choice is shown wherever the metric is (`euclidean (auto · quantitative
dataset)`). The six-object example's data are heterogeneous, so validation is not affected.

## ADR-014 — Engineering conventions

*Accepted, 2026-11-28.*

Python ≥ 3.11, developed in a project-local `.venv` on Python 3.12; `src/` layout, setuptools,
editable install with extras (`gui`, `release`, `docs`, `dev`). ruff (lint and format, line length
100), mypy strict, pytest with hypothesis and pytest-qt, coverage ≥ 90 %, pre-commit, GitHub Actions
on Windows, MkDocs Material, Conventional Commits, Keep a Changelog, Semantic Versioning, MIT.
Names: distribution and repository `eps-cis`, package `eps_cis`, command `eps-cis`, GUI script
`eps-cis-gui`, environment variable `EPS_CIS_DATASETS`, display name "ε-CIS". The repository is
github.com/ktuhtabayev/eps-cis, public and the same as the local project (ADR-038).

## ADR-015 — The unpublished material stays local

*Accepted, 2026-11-28.*

`resources/` holds the author's material: the six-object example, the step-by-step guide, the
title note, the first written definition, the article in preparation and `resources/AI Agent/`
(the build instructions). It is listed in `.gitignore`, stays on disk unchanged and is not part of
the repository; the example, the guide and the title note were committed until release 1.0.0 and
were then removed from the history (ADR-038). The datasets are committed, except the six of
ADR-036. The datasets are stored byte for byte (`-text`); other text files use LF.

## ADR-016 — Independence

*Accepted, 2026-11-28.*

ε-CIS is our own procedure, and the project stands on its own. Nothing in it — code, comments,
docstrings, tests, configurations, documentation, decisions, README, CLAUDE.md, CHANGELOG,
generated exports, GUI and CLI texts, figure labels — nor any commit message names another
project or its paths, or says that something was taken from elsewhere. The texts call the
procedure "the procedure", "the definition" or «Алгоритм селекции обучающей выборки для задачи
регрессии» (ADR-037). Every decision here gives its own reasons.

`tests/test_independence.py` enforces it: it keeps the forbidden terms encoded (so that the test
file does not contain them), and searches, case-insensitively, the project's files (tracked and
untracked, not ignored), the generated outputs (`exports/`, `runs/`, `site/`) and
`git log --all --format=%B`. Numbers are matched as whole tokens (`327.2727` is not a match). Only
`resources/` — the author's material: the six-object example, the guide, the first written
definition and `resources/AI Agent/`, git-ignored and never modified — is exempt. Generated
files store paths relative to the project, never absolute ones. The check runs before every
release; a hit in a commit message is reported to the author, and the local history is rewritten
only with the author's consent.

## ADR-017 — Findings for the article

*Accepted, 2026-11-28. Numbers: `exports/article/numbers.json` (`eps-cis article`).*

Reported, not "fixed" — the defaults follow the text:

- ε with "+" depends on the level of y, not its spread: adding a constant to y changes ε although no
  difference in y changes. On all 333 penguins k = 2 gives ε = 4,500 g, more than the whole range
  (3,600 g), so every pair is ε-close.
- Blocking by r ← −r also removes the object from every later L (ρ < a negative r never holds), so
  blocked objects stay in D for good. On 333 objects at k = 10 this decides most of the result:
  |R| = 95, |D| = 238 after 239 iterations literally; |R| = 252, |D| = 81 with |r| (B = 2).
- The strict "<" always leaves the farthest ε-neighbour on its sphere and out of L.
- L is geometric: it can hold objects far from Sᵢ in y.
- The condition g(Sⱼ) > 1 never decides anything: every object of D with r > 0 has g ≥ 2 (an object
  whose g falls to 1 leaves D at once), so «изначально» and the current counter give the same L.
- |L| = 0 cannot happen: ρ(Sᵢ, Sᵢ) = 0 < r(Sᵢ) and g(Sᵢ) ≥ 2, so Sᵢ ∈ L.
- The note of Step 2 says the negative r are assigned «на шаге 4»; the blocking is done in Step 5б.
- The names of R and D (ADR-005): the article must state which set is the training sample.
- **On the dataset folder** (k = 10, literal reading; T06, T08, T12):
  - |R|/m ranges from 0.009 (Glass) to 0.53 (College-Private);
  - D ends as the blocked objects plus those with g = 1 — by construction, since Step 6 runs
    until no object of D has r > 0;
  - the 16 readings move |R| widely on every dataset, from 95 to 273 on Penguins (333, 6, 3) and
    from 1,191 to 3,957 on Credit-Data;
  - on Glass (y from 1.51115 to 1.53393) the literal ε = 0.3045 exceeds the range of y thirteen
    times, every pair is ε-close and |R| = 2; reading 2111 gives |R| = 63.
- **As training samples** (1-NN, 10 folds, 100 random draws, seed 0; ADR-028):
  - cross-validated, R predicts worse than all objects on every dataset, and random subsets of
    its size do at least as well in at least 99 of 100 draws: R is what ε-CIS removes, not a
    training sample;
  - D comes close to all objects (median MAE ratio 1.01; below 1 on 7 of 16 datasets); random
    subsets of its size do at least as well in at most 10 of 100 draws on 7 datasets, and in at
    least 93 on 6;
  - in-sample, D predicts the objects of R worse than all objects predict themselves
    leave-one-out (median MAE ratio 1.47), and random subsets of D's size predict their
    complements at least as well in at least 99 of 100 draws on 15 datasets: the objects ε-CIS
    removes are harder to predict from D than objects removed at random;
  - the baselines are at least as good as D on most datasets (DiscENN best on 8, RegENN on 5 —
    mostly by keeping every object).
  - On Cats, ties at ρ = 0 combined with a file ordered by the target bias 1-NN (the threat to
    validity in [The article](article.md#threats-to-validity)).

## ADR-018 — Configuration and run folders

*Accepted, 2026-11-28.*

- Typed, strict, immutable pydantic models; YAML, TOML or JSON; the SHA-256 of the canonical JSON
  form identifies a configuration. Relative dataset paths are taken against the configuration
  file. The `eps_cis` section holds the one parameter k and the readings A, B, C, T. A YAML or TOML
  file starts with a header that names the preset and k and flags every non-literal reading (⚠).
- `configs/default.yaml` (the six-object example's experiment: the six objects, k = 10, literal) and
  `configs/penguins-333.yaml` (the full version) are written by the package
  (`eps-cis config init`); a test keeps them equal to what the package writes.
- A run folder holds the configuration, the dataset as JSON (independent of the file it came
  from, with its lab table), ε, Step 1 and the trace, R and D in the author's lab layout
  (`selected.dat|csv`, `reduced.dat|csv`) and a manifest with the versions (package, Python,
  numpy), the hashes of the configuration and the dataset, the metric chosen, the flagged readings
  and the SHA-256 of every file. Paths are relative to the project. `load_run` refuses a folder
  whose files changed and repeats the run to check that it gives the stored R and D.

## ADR-019 — Analyses: the 16 readings and the k sweep

*Accepted, 2026-11-28.*

- `compare_readings` is *Readings (Switches)* extended to T: every reading on one sample, Step 0
  once, ε and Step 1 once per reading A and T (the switches that change them), Steps 2–7 for every
  B and C; it reports ε, the processing order, R, D, the iterations, D and R by the file's class
  and the mean target of both sets — the lower table of *Full Dataset Run (333)*.
- `k_sweep` is the upper table of *Full Dataset Run (333)*: |R|, |D|, the objects with g = 1 and
  the iterations for k = 2 … 40 under both ε formulas, the other readings fixed. A k at which
  ε ≤ 0 is reported as undefined, not skipped.
- Every run of an analysis uses min–max over the objects run, as the six-object example does.

## ADR-020 — Exports: one table model, many formats

*Accepted, 2026-11-28.*

- Every export reads the same plain tables (`eps_cis.export.tables`) and figures
  (`eps_cis.export.figures`), so CSV, JSON, Markdown, LaTeX, Excel, HTML and the GUI cannot
  disagree. Every table mirrors a section of a sheet of the six-object example and names that sheet; the
  Excel export stacks the tables of one sheet on one sheet, in the order of the six-object example, with the
  six-object example's tab colours, header colours and cell tints.
- CSV and JSON keep every value exactly (floats in their shortest round-trip form) and are
  deterministic — the same run gives byte-identical files (a test checks it); Markdown, LaTeX and
  HTML show up to 10 decimals. Text files are UTF-8 with LF; CSV files start with a byte-order
  mark, so Excel shows S₁, ρ and ∅. LaTeX tables use booktabs rules, no vertical rules, a caption
  and a label. Figures carry no creation date.
- m × m tables are built up to 400 objects (CSV, JSON, Excel) and shown in the text reports up to
  60; the per-iteration blocks of *ε-CIS Iterations* are built up to 60 objects. Larger samples
  keep every per-object and per-iteration summary.
- Formats are plug-ins (`eps_cis.exporters`); `export_result` writes `csv/`, `run.json`,
  `report.md`, `latex/`, `tables.xlsx`, `figures/` (PNG, SVG, the iterations as a GIF),
  `report.html` and `datasets/` (R as `selected.dat|csv`, D as `reduced.dat|csv`, the author's
  lab layout). A non-literal reading is flagged (⚠) in every report.

## ADR-021 — One colour per meaning

*Accepted, 2026-11-28.*

- A table cell or column header carries a *mark* — what it means — and `eps_cis.export.theme`
  gives it its colours: the six-object example's own legend (*Overview*) for the kinds of columns and the
  steps of the algorithm, so the Excel export, the HTML report, the GUI and the console look like
  the six-object example. Every export explains the marks it uses.
- The figures use the Okabe–Ito colours in a fixed order, checked with the six-check palette
  procedure (OKLab, Machado protan/deutan/tritan simulation): R blue `#0072B2` and D vermilion
  `#D55E00` (ΔE 21.9 under colour-vision deficiency, 31.2 in normal vision), ε-close green
  `#009E73`, ε-far purple `#CC79A7`, members of L gold `#E69F00`. Every adjacent pair passes
  ΔE ≥ 8 except green–purple (7.6), which therefore always comes with a second encoding (circle
  versus triangle). Orange and sky blue are below 3:1 contrast on white and always carry labels.
  No meaning rests on colour alone: R is a square, D a circle, blocked spheres dotted.

## ADR-022 — Hyperspheres: the geometry of Steps 1–5

*Accepted, 2026-11-28.*

- `eps_cis.core.hyperspheres` computes the sheets *Hyperspheres (Step 1)*, *Hyperspheres
  (Iterations)* and *Hypersphere Data* for any m: what every sphere (Sᵢ, r(Sᵢ)) holds (ε-neighbours
  and ε-far objects strictly inside and on it), whose spheres hold Sⱼ (the potential L of its
  turn), the radial diagram of every object, the neighbourhood strips in Step 2 order, the
  ε-windows [y − ε, y + ε] and every iteration as the spheres of D around Sᵢ.
- The radial diagrams place the neighbours at their true distance ρ/ρ_max, in the centre's
  neighbour order clockwise from the top at equal angles 2π/(m − 1); only the distance to the
  centre carries meaning. The iteration diagrams put Sᵢ at the origin and every Sⱼ at distance
  ρ(Sⱼ, Sᵢ) at the angle of its index (2π/m), with a circle of radius |r(Sⱼ)|, scaled by the
  largest ρ + |r| over D; a circle is drawn for r > 0 or a blocked r < 0, a point for every object.
- The six-object example's own rules are kept: the Step 1 column view and the count of ε-far objects use the
  strict "<" whatever reading C is (they describe the spheres, not L); an ε-close object at ρ = r
  carries the label "= r".
- Everything is validated cell by cell: 120 + 331 + 7,525 checks, `#N/A` cells compared as
  "point absent". Other readings or another k fail these sheets.

## ADR-023 — The 2-D map: classical MDS oriented by the target

*Accepted, 2026-11-28.*

The map of *Charts* is classical multidimensional scaling of ρ: B = −½·J·ρ²·J with
J = I − 11ᵀ/m, the two leading eigenvectors scaled by √λ, the coordinates stored with 6 decimals.
An eigenvector's sign is arbitrary and must be fixed by a rule. "The component of largest magnitude
is negative" fixes the first axis of the six-object example but mirrors the second, so it is not used. The
rule is taken from the problem itself: **every axis is oriented so that the target y increases
along it** (positive covariance of the coordinate with y); an axis without covariance falls back to
"its component of largest magnitude is negative". On the six objects this reproduces the stored
coordinates exactly (S₁ at x < 0, y > 0; the heaviest penguin S₅ in the upper right) and the note
(correlation with ρ = 0.963, stress-1 = 0.12); the heavier objects lie to the right and up in every
map, which makes the maps of different datasets read alike. The map only shows the arrangement:
every computation uses ρ.

## ADR-024 — The command line

*Accepted, 2026-11-28.*

- `eps-cis` (typer; also `python -m eps_cis`) is a thin layer over the services: it parses
  options, calls the same runner, analyses, validation and exporters as the desktop application
  and prints the same tables (ADR-020), so the console, the exports and the GUI cannot disagree.
- Commands follow the six-object example and the article: `run` (ε, Step 1, the iterations, R and D, the
  cases; `--save`, `--export`), `spheres` (Steps 1–5 as spheres), `readings` (the 16 readings),
  `sweep` (the k sweep), `evaluate` (R and D as training samples, one dataset, several or
  `--every-dataset`), `validate` (every computed sheet), `article` (ADR-029); `runs` and `export`
  repeat saved run folders; `data`, `config` and `plugins` inspect the inputs; `gui` starts the
  desktop application. A reading is the code of A, B, C, T (`-r 1211`); k is `-k`.
- Exit codes: 0 success, 1 a failed check (validation, the dataset folder, a run folder that no
  longer repeats), 2 a usage error (an unknown dataset, an invalid configuration, k < 2, ε ≤ 0).
  Errors are one line on stderr.
- Output is UTF-8 on every Windows code page (S₁, ρ, ε, ∅, ⚠); colours (ADR-021) only on a
  terminal and never with `NO_COLOR`; every non-literal reading is flagged with ⚠.

## ADR-025 — The desktop application

*Accepted, 2026-11-28.*

- **PySide6** (the extra `gui`; `PySide6-Essentials` is enough) with matplotlib's Qt canvas; the
  package imports Qt only inside `eps_cis.gui`, so the library and the command line run without
  it, and `eps-cis gui` explains how to install it when it is missing.
- **The GUI computes nothing.** Every page calls the services and draws the exporters' tables and
  `draw_*` figures (ADR-020); a choice the page makes for the user — the last column of a table
  as its target, the reading in the status bar — is passed to the services explicitly, never
  guessed there.
- **Seven pages** in the order of the work: Dataset, Configure, Run, Results (every table of the
  six-object example and the hypersphere explorer), Readings, Training samples, Export. A non-literal
  reading is flagged ⚠ on every page that shows a run.
- **Long work runs in the background** (a worker thread per task, results delivered on the GUI
  thread, the thread waited for before it is released); figures are made outside pyplot, so
  nothing keeps them alive and no worker touches the window system.
- **Light, dark or the system's theme** and a zoom of 85–175 % change the palette and the fonts,
  never the meaning of a colour (ADR-021); both are remembered with the window's geometry.
- **Self-test.** `eps-cis-gui --self-test [REPORT]` drives every page without a user and checks
  the six-object example's R = {S₁, S₃, S₄}; the tests (`-m gui`, offscreen, their own settings file) and
  the executable's build (ADR-026) run it.

## ADR-026 — The portable executable

*Accepted, 2026-11-28.*

`scripts/build_exe.py` freezes the desktop application with PyInstaller (the extra `release`) into
a folder (`dist/eps-cis-gui/`, one-folder mode: it starts faster than a one-file executable and
needs no unpacking) and packs it as `eps-cis-gui-<version>-windows.zip`; nothing is installed.
Tools and unused extras are excluded; Qt's software OpenGL renderer and its translations other
than English are removed. The built-in datasets travel inside the package, so the executable works
on a machine without the project. The Windows version resource (Properties → Details: file and
product version, description, copyright) is written from the package's version, the
application's title and `LICENSE`. The script then runs the frozen application's self-test in an
empty folder — it must give the six-object example's R = {S₁, S₃, S₄} and exercise every page and export — and
fails the build if any check fails; the continuous integration builds it on every push and keeps
it with the self-test report.

## ADR-027 — Documentation and releases

*Accepted, 2026-11-28.*

- **Documentation.** MkDocs with the Material theme (the extra `docs`); the pages are `docs/*.md`
  and the changelog is included from `CHANGELOG.md`; `mkdocs build --strict` must pass (every link
  and anchor resolves). The figures of *Visualizations* are drawn by `scripts/doc_figures.py` and
  the screenshots of *Desktop application* by `scripts/gui_screenshots.py`, both from the default
  experiment, and are committed under `docs/images/`. The repository is private until the article
  is published; the continuous integration publishes the site from `main` only once it is public.
- **Offline.** The executable carries the site built for reading from disk (`documentation/`
  beside `eps-cis-gui.exe`, `.html` links, the search index as a script, the system fonts);
  Help → Documentation opens it, and the self-test fails without it.
- **Releases.** Semantic Versioning; the version lives in `pyproject.toml`. A release moves the
  `Unreleased` entries of `CHANGELOG.md` under the version and date, is merged into `main` and is
  tagged `v<version>` (annotated). A pushed tag makes the continuous integration build the
  executable of exactly that commit and create the GitHub release with the changelog entry.
- **0.1.0** (2026-11-28) is the first release: the validated algorithm, the evaluation with the
  baselines, the article's material, the command line, the desktop application, the executable
  and this documentation. Nothing is pushed until the author decides.

## ADR-028 — R and D as training samples: the evaluation

*Accepted, 2026-11-28.*

The definition does not say which of R and D is the training sample nor how it is judged;
the article needs evidence. The evaluation is an option of the analysis, not of the configuration:

- **The rule.** k-NN regression under the metric of the run: the mean target of the
  `n_neighbours` nearest training objects (default 1), equal distances to the smaller index, as in
  Step 2. Measures: MAE, RMSE and R² (R² is undefined, NaN, when the predicted targets are all
  equal).
- **In-sample.** ε-CIS on E₀; R predicts D and D predicts R; random subsets of E₀ of the size of R
  (of D) predict their own complement, 100 draws; E₀ is predicted leave-one-out.
- **Cross-validated.** K folds (default 10) from a seeded permutation, sizes differing by at most
  one. For every fold V the other folds T are the sample: Step 0 fitted on T, ε from y of T,
  ε-CIS on T, V unified with the constants of T. R_T, D_T, random subsets of T of their sizes, and
  T predict V; predictions are pooled over the folds and the d-th draws of the folds are pooled
  into one draw. A fold where ε ≤ 0 is reported and left out.
- **Random ≥ R (D).** The number of draws whose MAE, RMSE or R² is at least as good as that of R
  (of D).
- **Randomness.** One seed (default 0); `SeedSequence([seed, stream, …])` gives the in-sample
  draws (stream 0), the folds (1) and every fold's draws (2, fold), so the number of draws never
  changes the folds. The exports record the numpy version.
- **Baselines** (ADR-030) run on the same distances, with the same rule and the same folds.

## ADR-029 — Material for the article

*Accepted, 2026-11-28.*

The results feed the journal article "Compactness-Radius Training Set Reduction for Regression";
every number in it must be traceable to a command.

- `eps-cis article` (and `scripts/article_assets.py`) regenerates `exports/article/` from fixed
  configurations and seeds: the worked example of the six objects step by step (Step 1, the
  queue, every iteration, R and D), the datasets, the results per dataset, the readings (six
  objects and every dataset), the k sweep (all 333 penguins and every dataset) and the evaluation
  (in-sample and cross-validated, with the random draws and the baselines).
- Tables as LaTeX (booktabs, captions, labels), CSV and Markdown; figures as PDF, SVG and 300 dpi
  PNG in one publication style (8–9 pt, colour-blind-safe palette, no titles — captions belong to
  the article), each for a one-column (3.5 in) and a two-column (7.16 in) layout.
- `numbers.json` holds every number the article quotes, named, with the configuration hashes, the
  seed and the versions of the package and numpy; `README.md` lists every table and figure with
  the command and configuration that produced it. Nothing records a date, so CSV, JSON and
  Markdown are byte-identical from one run to the next (a test checks it). Generated files are
  never edited by hand, and everything under `exports/article/` obeys ADR-016.

## ADR-030 — Baselines: established instance-selection methods for regression

*Accepted, 2026-11-28 (author: RegENN, RegCNN, DiscENN and DROP-RE / DROP-RT).*

The evaluation compares R and D with random subsets; the article also needs the established
methods. Each was implemented from its publication (the authors' own versions of the papers and
their published code were read; references verified):

| Name | Method | Reference |
|---|---|---|
| `regenn` | RegENN: in dataset order, x is removed at once when \|y − ŷ\| > α·σ, ŷ the mean and σ the sample standard deviation of the targets of its k nearest neighbours in the current set; α = 5 | M. Kordos, M. Blachnik, ICANN 2012, LNCS 7553, 263–270, doi:10.1007/978-3-642-33266-1_33 (Alg. 1) |
| `regcnn` | RegCNN: P = {x₁}; one pass; x joins P when the k nearest objects of P predict it worse than α·σ (σ over its k nearest neighbours in the sample); α = 0.25 | same paper (Alg. 2) |
| `discenn` | DiscENN: y in equal-width bins — 1 … 10 bins, the number minimizing the leave-one-out entropy estimate; a bin with one object rules that number out — then Wilson's ENN on the bins (a tied vote keeps) | Á. Arnaiz-González, J. F. Díez-Pastor, J. J. Rodríguez, C. García-Osorio, Expert Systems with Applications 54 (2016) 340–350, doi:10.1016/j.eswa.2015.12.046 |
| `drop2-re`, `drop3-re`, `drop2-rt`, `drop3-rt` | DROP2/DROP3 with (k + 1)-neighbour lists and associates (removed objects stay associates); RE: remove x when Σ\|y(a) − ŷ without x\| ≤ Σ\|y(a) − ŷ with x\|; RT: remove x when at least as many associates are within α_D·σ without x as with it (α_D = 0.5); RT and DROP3 visit the objects by the distance to their nearest enemy (\|y − y′\| > α_E·σ over its k nearest), furthest first; DROP3 filters with RegENN first | same authors, Neurocomputing 201 (2016) 66–81, doi:10.1016/j.neucom.2016.04.003 (Alg. 2, 4), on D. R. Wilson, T. R. Martinez, Machine Learning 38 (2000) 257–286 |

Choices where the sources leave room (recorded so the article can state them):

- **The model** inside every method is the unweighted k-NN mean with k = 9 (the papers'
  experiments), on the run's own distances (min–max, the metric of the dataset type), neighbours
  ordered by (ρ, index); σ is the sample standard deviation (n − 1), and α itself when fewer than
  two values exist (the authors' code).
- **RegENN** removes at once and decides on the shrinking set (the 2012 pseudocode, the later
  papers and the code), not in a batch at the end.
- **RegCNN** makes one pass from the first object; σ comes from the k nearest neighbours in the
  whole sample.
- **DiscENN** uses true equal-width bins of the chosen number (not the discretizer's internal
  width of range/10); the ENN vote uses the original set.
- **DROP**: no tolerance in the RE criterion (the paper); ties remove (the paper); the nearest
  enemy uses α_E·σ over the k nearest neighbours of x (the code, which Table 1 of the paper
  supports); α_E = 5 for DROP3-RE and 4 for DROP2-RT and DROP3-RT (the paper's values for a k-NN
  regressor without noise); DROP2-RE is not sorted (the paper); no removal of duplicates
  beforehand (the paper does not mention it).

Every baseline runs on the training sample of the evaluation — E₀ in-sample, T in every fold —
and is measured by the same k-NN regression on the same folds and draws (ADR-028). `eps-cis
evaluate --baselines all` and the article's material include them; CRDISA joined later (ADR-039)
and is not part of the article's material, which keeps these seven.

## ADR-031 — Ties in the k-NN regression: the average rule

*Accepted, 2026-12-12 (revision; the legacy rule stays available).*

Several training objects can lie at exactly the same distance from a held-out object — on Cats,
one quantitative feature with one decimal and the class make many objects coincide (ρ = 0). The
rule of release 0.1.0 took the first k objects by (ρ, index); since many files are ordered by the
target, the smaller index is not a neutral choice. The k-NN regression now has the option
`tie_rule`:

- `average` (default): k = 1 predicts the mean target of all training objects at the minimum
  distance; k > 1 the mean target of all objects at distance ≤ d_k, the k-th smallest distance.
  Distances are compared exactly (they are rounded to 10 decimals in Step 0, ADR-012), so ties are
  ties of the rounded values. The rule does not depend on the order of the training objects.
- `index`: the first k objects by (ρ, index) — the rule of release 0.1.0.

The rule applies to every k-NN prediction of the evaluation: the cross-validated predictions, the
in-sample leave-one-out predictions and the random subsets. The baselines keep their internal
rule as published — neighbours by (ρ, index), DiscENN's tied vote keeps the object — because their
selection is defined that way; the revision's report lists every baseline's internal rule.
`eps-cis evaluate --tie-rule` chooses the rule; `eps-cis article` keeps `index`, and its numbers
are those of release 0.1.0 except the two configuration hashes (`tests/golden/test_legacy.py`
compares all 1,709 numbers with the submitted `numbers.json`).

## ADR-032 — Empty training samples and undefined folds: the fallback

*Accepted, 2026-12-12 (revision).*

ε-CIS can return an empty D: three objects with one nominal feature of three values (every ρ = 1)
and targets 10, 10.5 and 11 give, with p = 2 and the literal reading, ε = 10.5, r = 1 for all and
|A| = 3, so D = ∅. The definition is not changed: the result exposes `empty`, logs a warning, and
names its parts (`removed_as_candidates` = A, `blocked_candidates` = B, `removed_by_counters` = C,
`idle` = I₀). A held-out fold may also leave ε undefined on T (ε ≤ 0).

When a training sample is empty, or ε-CIS is undefined on a fold, the held-out objects are
predicted from the whole training part T instead (in-sample: leave-one-out from E₀). Every such
event is counted per dataset, seed and method (`Part.fallbacks`, the column `fallbacks` of the
revision's grid) and listed in the notes, so a reader sees how often the fallback decided a number.

The error raised for ε ≤ 0 names the failed condition: under A = 1, min y + max y > 0 (with the
values of min y + max y and ε); under A = 2, a target that is not constant.

## ADR-033 — The divisor of ε is called p

*Accepted, 2026-12-12 (revision).*

The divisor of ε (ε = (min y + max y)/p, ADR-010) was called k, the same letter as the k of the
k-NN regression — a confusion the revision removes. Every user-facing name is now p: the
configuration key `eps_cis.p`, the CLI option `--divisor/-p` (and `--divisors` of `sweep`), the
GUI's labels, the tables and figures, the run manifests (`p`). The old names keep working: the
configuration key `k` is read as p (both at once is an error), `-k` stays an alias of the CLI
options, and a manifest that records `k` is read. The legacy keys of the article's
`numbers.json` (`worked.k`, `penguins_333.k2.*`) are kept unchanged, so that the submitted numbers
stay addressable.

## ADR-034 — An experimental decrement of the counters

*Accepted, 2026-12-12 (revision; an option, not a reading).*

When a candidate Sᵢ is blocked (L ≠ {Sᵢ}), Step 5b lowers the counter g of every other member Sⱼ
of L. The option `eps_cis.decrement: target-neighbours` lowers only the counters of the Sⱼ whose
ε-neighbourhood N(j) contains Sᵢ. It is not one of the 16 readings and not a correction of the
definition; it exists for one ablation of the revision. The default `all` is the definition. A
configuration that uses the option is flagged (⚠ "experimental option") in its header, the CLI,
the GUI and every export, and never matches a preset.

## ADR-035 — The revision's experiments: `eps-cis revision`

*Accepted, 2026-12-12 (revision).*

One command writes the material of the revised article into `exports/revision/`, the counterpart
of `eps-cis article` (ADR-029), which stays as it was for the submitted version.

- **The grid** (`services/revision/grid.py`). One cell = one dataset, one seed, one stage; the
  folds of seed s are those of the evaluation with seed s (stream 1). In each fold: Step 0 on T
  only; ε-CIS for the variants 1111, 2111, 1211, 2211 × p ∈ {5, 10, 20, 40}, R and D both kept;
  the eight baselines (ADR-039), once per fold; k-NN with k ∈ {1, 3, 5, 9} (tie rule `average`) and k = 1
  with the rule `index`, for every training sample and for T; 100 random subsets of the size of R
  and of D for 1111 and 2111 at p = 10 (k = 1, both rules). The draws of 1111 at p = 10 use the
  fold's stream (2, fold) of the evaluation, those of 2111 the stream (3, fold): with the rule
  `index`, seed 0 reproduces the cross-validated numbers of release 0.1.0 exactly (tested on Cats;
  the report repeats the check on every dataset). Stages: `main`; `no-class` (the class-label
  feature left out, Zhuravlev's metric on every dataset so that only that feature changes, 1111
  and 2111 at p = 10, baselines rerun); `decrement` (ADR-034, 1111 and 2111 at p = 10, k = 1,
  T and the baselines taken from `main`).
- **Pooled scores.** The predictions of the folds are pooled; MAE, RMSE and R² are computed over
  all objects. The MAE ratio of a method is its MAE over the MAE of T (same dataset, seed, k and
  rule). The share kept is the mean of |subset|/|T| over the folds.
- **Cache and resumption** (`runner.py`). A cell is saved as JSON + NPZ when it finishes, under a
  key made of the stage's settings and a fingerprint of the computing modules (core, data,
  configuration, evaluation, grid) taken from their syntax tree without docstrings, comments and
  the texts of errors and log messages: rewording never invalidates the cache, a change of the
  computation always does. A run skips the saved cells.
- **Parallelism.** Worker processes (logical cores − 1 by default), one BLAS thread each, a fresh
  process per cell; the largest datasets first; a cell starts only while the estimated memory of
  the running cells stays within 70 % of the memory available now plus the estimates of the
  running cells (checked before every start).
- **Timing** (`timing.py`). After the grid, sequentially, one fresh single-threaded process per
  dataset: per fold of seed 0, Step 0, ε-CIS's Step 1 and Steps 2–7, each baseline and the
  predictions (k = 1, 9); medians of 3 repetitions of `perf_counter` and `process_time`; the peak
  memory by `tracemalloc` in an extra repetition, RSS by psutil. Scalability: Credit-Data
  subsamples m ∈ {500, 1000, 2000, 4037}, 5 each, the fit time (Step 0 + selection) of ε-CIS and
  every baseline and the slope of log time against log m.
- **Provenance** (`provenance.py`). Every output records the command, the git commit (flagged when
  the source differed from it), a SHA-256 fingerprint of the package's source files (so a copy
  without history can be matched to the outputs), the versions and the settings and seeds.
- **Outputs** (`material.py`, `summaries.py`, `plots.py`, `outputs.py`, `report.py`). Built only
  from the saved cells and measurements, plus analyses of ε-CIS on all objects of every dataset
  (the decomposition |R|, |A|, |B|, |C|, |I₀|, |D|; the removed share over p; q = max y / min y
  and |A|, |C|, |R| at p = 2; the Gower check; the visiting order π of the six-object example
  under T1 and T2; the share kept per target decile and the distance of each removed object to
  its nearest kept one; D predicting R in-sample). Conventions: the per-dataset value of a method
  is its mean over the seeds; summaries over datasets take the median; "lowest" counts the
  datasets where a method's ratio is the minimum of the eleven compared methods (D of 1111 and
  2111, the eight baselines, T), ties counted for each; the Friedman test, the Nemenyi critical
  difference (α = 0.05) and two-sided Wilcoxon signed-rank tests of each D against the nine
  others, Holm-adjusted over these 18 comparisons, use the per-dataset mean ratios. Tables are
  written three times: CSV with the exact values, Markdown and LaTeX rounded as in the article
  (ratios 3 decimals, shares 2), the caption above. Figures: serif (Times New Roman) 8 pt at a
  width of 7.5 or 15.5 cm, grayscale-safe markers and line styles, PNG at 600 dpi and PDF with
  embedded TrueType fonts, the caption (to go below) in the metadata. `numbers.json` names every
  number the article may quote; `REVISION_REPORT.md` quotes them with their names. The values
  printed in the submitted article are kept in `report.py` as the "old" side of the manuscript
  guide and are checked against the legacy setting rebuilt from the grid (seed 0, rule `index`)
  and against ε-CIS on the whole datasets; a mismatch is reported, not hidden.
- scipy and psutil are optional (`pip install eps-cis[analysis]`); only the statistics and the
  memory measurements use them.

## ADR-036 — Which datasets the repository holds, and the download-and-prepare script

*Accepted, 2026-12-12 (revision).*

The data files keep the licences of their sources, and the repository's MIT licence covers only
the code. The licence of each dataset was read at its source (DATASETS.md):

- Ten datasets clearly allow redistribution, and the repository holds them: eight from UCI under
  CC BY 4.0, Penguins under CC0, and Cats under GPL-2 | GPL-3, whose GPL-3.0 text is in
  `datasets/LICENSES/`.
- Six do not clearly allow it:
  - College, Hall-of-Fame and Irish: their owners restrict copying or use.
  - Credit, Scat and SA-Heart: they carry only the licence of the R package that ships them, and
    the original source states nothing.

The package's built-in copies (ADR-009) follow the folder: the repository holds the built-in
copies of the ten datasets and of the default dataset only. The code fingerprint of the
revision's cache (ADR-035) covers the built-in copies, so a clone shows the recorded fingerprint
once the script below has run.

`scripts/fetch_datasets.py` provides those six, and their built-in copies. It downloads each from a
pinned source: a version tag of the CRAN package's GitHub copy, or a fixed commit of an ARFF
collection. It checks the source's SHA-256 and prepares the files with the documented preparation.
Then it writes them through the package's own writer and checks the SHA-256 of every file written.
`--check` checks all files present against the recorded hashes.

The prepared files are the ones the published results were computed from, byte for byte; the
script was verified against them. It needs only the standard library, numpy and this package. R
data files are read by a small reader of R's documented serialization format (XDR, with gzip,
bzip2 or xz), so no package for R data is needed.

The per-dataset ReadMe files and `datasets/Datasets-Tree.txt` were the working notes for the
preparation. DATASETS.md now gives that content in English, so the notes stay out of the public
repository.

## ADR-037 — Neutral wording: the procedure, the definition, the six-object example

*Accepted, 2026-12-12 (revision).*

ε-CIS is our own procedure, and the texts say so. The code, the documentation and the outputs
call it "the procedure" or "the definition", never a statement handed over from elsewhere. The
Excel file that specifies the procedure on six penguins is "the six-object example".

The rename reaches the identifiers too, because a public reader sees them:

- `eps_cis.services.example` (was the module named after the old term), with `find_example`,
  `validate_example`, `ExampleCells`, `example_config`, `example_p` and `example_readings`;
- the format `eps-cis-example` of the example's *Dataset* sheet, `load_example_dataset`;
- `Readings.example_code`, the three-digit code of the example's *Readings (Switches)* sheet;
- `eps-cis validate --example PATH` (short `-e`);
- the Excel export `tables.xlsx`, written by `write_xlsx`;
- `TITLE_RU`, the Russian title of the procedure.

The Excel files are opened with `openpyxl.open`. The only remaining use of the old term is the
name of openpyxl's own class, imported once in `eps_cis.export.excel` as `Book`.

The code finds the example and the step-by-step guide in `resources/` by their file names. The
repository does not hold `resources/` (ADR-015), so the tests that need those files carry the
marker `resources` and are skipped without them (as the tests marked `fetched` are skipped without
the six fetched datasets, ADR-036), and CI runs `eps-cis validate` only where the example is
present. The tests of `tests/test_validation_checkers.py` run every checker of `eps-cis validate`
on the built-in six objects without the file.

No number changes: the rename changes names, texts and messages only. It changes the code
fingerprint of the revision's cache (ADR-035), so the grid of `eps-cis revision` is run again on
the renamed code, and its cells are compared with those of the run before the rename.

## ADR-038 — The GitHub repository is the local project

*Accepted, 2026-12-13 (release 1.0.0).*

The repository github.com/ktuhtabayev/eps-cis is public and is this project as it is, like the
author's other repositories: its real history with every commit message and trailer, CLAUDE.md,
the AI-related files and their wording. There is no separate clean copy and no squashed history;
the allow-list export planned for the revision (`publish/`) is withdrawn.

Git keeps out only what may not be published: `resources/`, the author's material (ADR-015), and,
for their licences, the six fetched datasets, their built-in copies and their cells in
`exports/revision/cache/` (ADR-036). The cells hold per-object predictions; with 1-NN a prediction
is the target value of a training object, so the cells of those six datasets would publish most
of their target column. Every other output of `exports/revision/` is committed: the revision's
tables, figures, `numbers.json`, report, timing and the grid cells of the ten datasets the
repository holds. `scripts/reproduce.py` downloads the six datasets and computes their cells. CI
downloads them too, before the tests only: the job that builds the Windows executable never does,
so the released executable holds the default dataset and the ten datasets of the repository.

Before the repository was made public, the six datasets and the files of `resources/` had been
committed from the start. To publish the history without them, it was rewritten once with
`git filter-repo`, which removed exactly those files from every commit: the commits, their
messages and their trailers are kept, their IDs changed. Release 0.1.0 and its tag were removed,
because the commit they named no longer exists. Nothing else on GitHub is rewritten, deleted or
force-pushed without the author's consent.

*Confirmed by the author, 2026-12-20.* The local project and the GitHub repository are the same: no
clean copy, no squashed history, no rewriting. Git keeps out only `resources/` and the six fetched
datasets with their cells in `exports/revision/cache/`.

## ADR-039 — CRDISA, an eighth baseline; SBNNR not implemented

*Accepted, 2026-12-13 (author: CRDISA from the equations of its paper; SBNNR's exclusion
justified; release 1.1.0).*

Reviewer 3 asked for the recent instance-selection methods for regression [19] and [20] of the
manuscript, or a justification of their exclusion.

**[19] CRDISA** — L. Yin, W. Cai, Z. Li, X. Hou, "A distributed instance selection algorithm based
on cognitive reasoning for regression tasks", Applied Sciences 16 (2026) 913,
doi:10.3390/app16020913 — is the eighth baseline, `crdisa`, implemented from the paper's
Eq. (1)–(8) and Alg. 1–5: the training sample in two random halves; each half in turn holds the
experts and the other the validation objects; expert xᵢ estimates a validation object x by
ŷ = yᵢ + mean(yᵢ − yₚ) over the k difference vectors xᵢ − xₚ nearest to xᵢ − x (Eq. 4) and is
right on x when |ŷ − y| ≤ λ·σ, σ over the k nearest neighbours of x (Eq. 5–6); the validation
objects that more than half of the experts get right are reliable (Eq. 7), the experts right on
more than half of them are kept (Eq. 8), and the two halves' kept experts are joined. k = 9 and
λ = 2.5, the paper's values. Choices where the paper leaves room:

- **One machine.** The Spark partitions only distribute the work; the selection does not depend
  on them.
- **The halves**: a random permutation cut into ⌊t/2⌋ and ⌈t/2⌉ objects (the paper:
  `randomSplit([0.5, 0.5])`, "two subsets of approximately equal size"). The permutation's seed
  comes from the run's stream (20, fold) (`seeded_params`), so every seed and fold has its own
  halves and every run repeats them.
- **The distances.** With the Euclidean norm, the k difference vectors xᵢ − xₚ nearest to xᵢ − x
  belong to the k objects xₚ nearest to x. CRDISA therefore runs, like the other baselines, on
  the run's own distances — Euclidean on the quantitative datasets, the paper's metric there;
  Zhuravlev on the heterogeneous ones — with neighbours ordered by (ρ, index). The knowledge base
  of xᵢ leaves xᵢ out (Eq. 2). Eq. (4) is computed as 2yᵢ − mean yₚ, which is equal to it.
- **σ in Eq. (5)** is the population standard deviation (n) over the k nearest neighbours of x in
  its own half, x left out (the authors' code); without a neighbour, no expert is right on x.
- **Empty results.** A pass without a reliable validation object keeps nothing; an empty union is
  replaced by the whole training part (ADR-032). In the grid this happens on Penguins only, in 14
  of the 100 folds of the main stage (Table R10).
- **The authors' code differs from the paper in one sign.** It computes ŷ = yᵢ − mean(yᵢ − yₚ)
  = mean yₚ, so an expert's estimate does not depend on its own target. The estimates then
  differ between experts only where the expert is among the k nearest of x, and practically every
  expert is kept: on Cats, Glass, Heart-Disease-Hungarian, Penguins and Auto-MPG-Origin (seed 0,
  10 folds) that version kept 100 % of T, where the paper's equations keep 39–72 % (the paper
  reports 68.3 % over its 22 datasets). The author chose the paper's equations.
  `tests/test_baselines.py` checks the implementation against a word-for-word version of them in
  the difference space.

**[20] SBNNR** — R. Seyghaly, J. Garcia, X. Masip-Bruin, J. Kuljanin, "SBNNR: Small-size
bat-optimized KNN regression", Future Internet 16 (2024) 422, doi:10.3390/fi16110422 — is not
implemented (the author's decision), for three reasons:

- **It does not select a training subset.** A bat-algorithm search chooses the instances
  together with the features, a weight per instance, k, and the settings of a GAN that generates
  synthetic objects and of a DNN that derives new features; the final model is a weighted k-NN on
  the augmented, transformed data. Its training sample is not a subset of T, so the same k-NN
  regression cannot measure it.
- **It cannot be reproduced.** The paper gives no population size, number of iterations,
  frequency range, loudness or pulse rate of its bat algorithm, leaves out the velocity update,
  gives the length of a bat's position both as m + 2d + 9 and as m + 2d + 2, and publishes no
  code. Its instance part alone, with settings of our choosing, would be our method under its
  name.
- **Its cost.** 1.2–2.9 hours per dataset of 20–308 objects (its Table 7), against the grid's
  1600 folds per stage.

The revision's grid and timing include CRDISA: eight baselines, eleven compared methods in the
Friedman test, and Holm over 18 Wilcoxon comparisons. The code fingerprint changes, so every cell
is computed again; the other methods' code is unchanged, and every cell of release 1.0.0 was
compared with the new one: the folds, the selections, the predictions and the rows of every other
method are identical. The timing part measures every method again. The submitted article's
material keeps its seven baselines (`SUBMITTED`, ADR-029): `exports/article/`, the legacy test and
the legacy setting rebuilt from the grid (Table S7, `legacy.seed0.*`) do not change. `eps-cis
evaluate --baselines all` includes CRDISA.

## ADR-040 — The second round: `eps-cis revision2` adds analyses and changes nothing

*Accepted, 2026-12-20 (release 1.2.0).*

The second review asked for intervals, per-dataset results, the source of the class labels, the
full cost, more statistical detail and a measured failure mode. `eps-cis revision2` adds them in
`exports/revision2/`. The procedure, its 16 variants, the baselines, the grid, `exports/revision/`
and `exports/article/` stay as they are. `exports/revision2/round1_files.sha256` holds the SHA-256
of every file of the two folders from before this round; `tests/test_revision2.py` compares them.

- **Replay instead of a new grid.** The saved cells of round 1 hold the pooled scores, the folds,
  the baselines' subsets and the per-object predictions for k = 1. They do not hold the errors of a
  fold for k = 3, 5 and 9, the selections of ε-CIS, or the number of neighbours. The replay
  computes only these, for the stages `main` and `no-class`, 1111 and 2111 at p = 10, on the same
  folds and with the baselines' saved subsets. It compares every value that round 1 saved with its
  own (relative difference at most 1e-9) and stops at the first difference. A replayed cell holds
  means over folds and deciles only, no value of a single object, so the cells of all sixteen
  datasets are committed (ADR-036 keeps out per-object values).
- **Intervals per dataset.** The folds of repeated cross-validation share training objects, so a t
  interval that takes them as independent is too short. The corrected resampled t interval (Nadeau
  and Bengio 2003; Bouckaert and Frank 2004) multiplies the variance by 1/(r·K) + n_test/n_train,
  with r = 10 seeds, K = 10 folds, the mean n_test/n_train of the folds and r·K − 1 degrees of
  freedom. It is an approximation. The naive interval is given beside it. The unit is a fold: the
  ratio MAE(sample)/MAE(T) on the same held-out fold, and the difference. The mean of the fold
  ratios is not the ratio of the pooled errors, which the main table keeps.
- **Interval of a median over the datasets.** A percentile bootstrap over the datasets: 10 000
  resamples, seed 20261220, the same resamples for every method and k.
- **Interval of a paired difference.** The Hodges–Lehmann estimate (the median of the Walsh means
  of the per-dataset differences D − other) and the interval that inverts the exact two-sided
  signed-rank test. The test is the one of round 1: differences of 0 are dropped, equal absolute
  differences get mean ranks, and with zeros or ties p comes from the normal approximation. The
  Walsh means keep the zeros.
- **Friedman.** χ² with the tie correction stays the reported value. Beside it: χ² without the
  correction, χ² from the printed ranks, and the Iman–Davenport F.
- **Empty training samples.** Two alternatives to ADR-032 measure the influence of the fallback:
  the folds with an empty sample are left out (for CRDISA and T alike), and the mean target of the
  training part predicts in them. The rule of ADR-032 stays.
- **The class removed from some datasets.** The comparison is repeated with the cells of the stage
  `no-class` in place of those datasets: the four that the author named, the flagged ones
  (ADR-042), and all sixteen.
- **Memory of the selections.** Round 1 measured the peak of a whole fit, which is the peak of
  Step 0 for every method. The part `memory` measures every selection alone, ε-CIS (Steps 1–7) and
  the eight baselines, on the same subsamples, one thread, nothing else running.
- **The report** is written from `numbers.json` alone. Its words are in
  `services/revision2/report_texts.py`; a test writes it again from the committed numbers, and
  another checks what it says in words.
- **The title of the article** is now "Compactness-Based Instance Selection for Nearest-Neighbour
  Regression: Graph-Theoretic Analysis and Benchmark Evaluation". The software keeps its name.
- **Two figures** at the width of a column, 7.5 cm, saved without cropping, so that 8 pt is 8 pt in
  print.

## ADR-041 — The decile quota: an exploratory option outside the variants

*Accepted, 2026-12-20 (release 1.2.0).*

ε-CIS can keep few objects of a sparse part of the target range. The decile quota q measures a
possible remedy. It is applied to the output of ε-CIS on a training part: the part is split into ten
deciles of its own targets; where D keeps fewer than ⌈q · objects⌉ of a decile, removed objects of
this decile return to D until it keeps that many.

- **The order of return** is π, the visiting order of Step 2: the smallest radius first. The order
  of removal would also be reasonable. π was chosen because it is fixed before the first removal
  and orders the objects of Step 5a and of Step 5b alike.
- **Equal targets** stay in one decile, so a decile can be empty or larger than a tenth.
- **It is not a variant.** It lives in `eps_cis.services.revision2.quota`, outside the core, and has
  no configuration key, no CLI option and no place in the GUI. No number of ε-CIS includes it.
- **q = 0.10 and 0.20**, for 1111 and 2111 at p = 10. Random subsets have the size of the filled-up
  D and use the random stream of plain D, so a fold where nothing returns gives the same count.

## ADR-042 — Where the class labels come from

*Accepted, 2026-12-20 (release 1.2.0).*

The class stays a nominal feature by default (ADR-008). `eps_cis.services.revision2.classes` records
for every dataset the class column, what the source says about it (with its URL) and its relation to
the target. DATASETS.md shows the same. A dataset is **flagged** when its class may be derived from
the target, or recorded after the target and because of it. Eight are flagged: Arrhythmia,
Automobile, Contraceptive, Credit, German, Hall-of-Fame, Irish and SA-Heart. Only for Automobile does
the source itself say that the class starts from the target: the risk symbol starts from the price.
For the others the source gives a reason to ask, or says nothing; the flag is then our caution, not
a finding.
