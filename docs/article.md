# The article

The results feed the article *Compactness-Based Instance Selection for Nearest-Neighbour
Regression: Graph-Theoretic Analysis and Benchmark Evaluation*. Its material has three layers, and
none changes an earlier one:

| Folder | Command | What it holds |
|---|---|---|
| `exports/article/` | `eps-cis article` | the submitted version (this page, ADR-029) |
| `exports/revision/` | `eps-cis revision` | the first revision: the cross-validated grid (ADR-035) |
| `exports/revision2/` | `eps-cis revision2` | the second round: intervals, the supplement, the class labels, the cost, the failure mode (ADR-040) |

The article presents ε-CIS as a selection procedure with a proven structure and a fast selection,
whose accuracy is competitive and not superior. Its known failure mode is part of the results:
ε-CIS can thin a part of the target range, and on four of the sixteen datasets random subsets of the
same size are as good.

Every number of the submitted version comes from one command:

```text
eps-cis article                     # or: python scripts\article_assets.py
```

It writes `exports/article/` from fixed configurations and one seed, in about seven minutes on all
16 datasets: 12 tables, 8 figures and `numbers.json`. Nothing in it records a date, so the CSV,
JSON and Markdown files are byte-identical from one run to the next; generated files are never
edited by hand — change the code or the configuration and run the command again.

```text
exports/article/
  README.md            every table and figure with the command and configuration behind it
  numbers.json         every number the article quotes, named; configuration hashes, seed, versions
  tables/              Txx-*.tex (booktabs, caption, label), Txx-*.csv, Txx-*.md
  figures/one-column/  Fxx-*.pdf, .svg, .png (300 dpi), 3.5 in wide
  figures/two-column/  the same, 7.16 in wide
```

## Tables

| Key | Content |
|---|---|
| T01–T04 | the worked example: ε and Step 1 (g, r, 1/r), the queue, the iterations, R and D |
| T05 | the datasets and their regression targets |
| T06 | ε-CIS on every dataset (literal reading, k = 10): ε, iterations, \|R\|, \|D\|, blocked objects |
| T07, T08 | \|R\| under the 16 readings: the six objects, every dataset |
| T09, T10 | the k sweep: all 333 penguins under both ε formulas, every dataset |
| T11, T12 | R, D and the baselines as k-NN training samples: in-sample, cross-validated |

## Figures

| Key | Content | Layouts |
|---|---|---|
| F01 | the six objects on the 2-D map with R and D | one, two columns |
| F02 | the sphere of influence of S₁ (Step 1) | one, two columns |
| F03 | iterations 1 and 2 as spheres: the spheres that hold Sᵢ form L | one, two columns |
| F04 | neighbourhood strips in the Step 2 order | one, two columns |
| F05 | the ε-windows of the six objects | one, two columns |
| F06 | \|R\|/m against k on all 333 penguins | one, two columns |
| F07 | \|R\|/m against k on every dataset, both ε formulas (16 panels) | two columns (`figure*`) |
| F08 | cross-validated MAE of R, D, the baselines and random subsets relative to all objects | one, two columns |

The figures share one publication style: 8–9 pt text, the colour-blind-safe palette of ADR-021
with a second encoding (marker shape) wherever colour distinguishes, no titles (the captions
belong to the article).

## numbers.json

Names are dotted paths; quote them in the manuscript's sources so that every number can be found
again:

| Name | Meaning |
|---|---|
| `worked.epsilon`, `worked.g`, `worked.r`, `worked.queue_order`, `worked.iteration_t.*`, `worked.R`, `worked.D` | the worked example |
| `worked.readings.<code>.R`, `worked.readings.distinct_R` | the 16 readings on the six objects (7 different sets R) |
| `datasets.<id>.R`, `.D`, `.iterations`, `.epsilon`, `.blocked_in_D`, `.R_with_abs_r`, `.readings_R_range` | ε-CIS on every dataset |
| `evaluation.<id>.<part>.<sample>.<measure>` | MAE, RMSE, R² of `R`, `D`, `E₀` and every baseline; `part` is `in_sample` or `cross_validated` |
| `evaluation.<id>.<part>.size.<sample>` | the size of the training sample (the mean over the folds) |
| `evaluation.<id>.<part>.random_at_least_as_good_as_<R\|D>.<measure>` | of 100 random subsets of the same size, how many do at least as well |
| `config_hash.*`, `seed`, `evaluation.settings`, `versions` | what produced the numbers |

## Findings to report

The defaults follow the text; the findings are reported, not "fixed" (ADR-017):

- **ε with "+" depends on the level of y, not its spread.** On Glass (refractive index
  1.51115–1.53393) ε = 0.3045 is thirteen times the range of y, so every pair is ε-close and
  ε-CIS keeps 212 of 214 objects in D; with ε = (max y − min y)/k (reading 2111, T08) the same k
  gives |R| = 63. On all
  333 penguins k = 2 gives ε = 4,500 g, more than the range of 3,600 g.
- **Blocking decides the result.** A blocked object (r < 0) never enters L again, so it stays in D
  for good: on every dataset almost all of D is blocked (T06), and with |r| (B = 2) |R| grows,
  e.g. from 95 to 252 of 333 penguins.
- **R is not a training sample**: cross-validated, R predicts worse than all objects on every
  dataset and worse than random subsets of its size in at least 99 of 100 draws ([R and D as
  training samples](evaluation.md)). D is the reduced sample of
  Step 7 — «результирующая сокращенная выборка».
- **D keeps up on unseen objects, but the removed objects are the hard ones.** Cross-validated, D
  is within a median 1 % of all objects with 70 % of them; in-sample, D predicts the objects of R
  worse than random subsets of its size predict their complements (in at least 99 of 100 draws on
  15 of 16 datasets, 80 on the last).
- **The readings matter.** The 16 readings give 7 different sets R on the six objects and
  |R| = 95 … 273 on all 333 penguins.

## Threats to validity

- **Ties in the 1-NN rule.** Equal distances go to the smaller index (as in Step 2). Where many
  objects coincide in X and the file is ordered by the target, this biases the prediction: 141 of
  the 144 cats have a twin at ρ = 0, in all 390 twin pairs the smaller index has the smaller or
  equal heart weight, and 1-NN underestimates by 1.49 g on average — thinner samples have fewer
  twins, which is why random subsets of Cats can beat all of T. The rule is kept (it is the
  specified one) and reported.
- **One neighbour, one seed.** The evaluation uses 1-NN, 10 folds and 100 random draws with seed 0
  (ADR-028); `eps-cis evaluate --neighbours K --seed S` repeats it with others.
- **Baseline parameters** are the publications' values for a k-NN regressor without noise, not
  tuned per dataset (ADR-030).
- **The targets** were chosen by the rules of ADR-009; another quantitative feature as y gives
  another problem.
