# The algorithm

ε-Compactness Instance Selection (ε-CIS) is the algorithm of *«Алгоритм селекции обучающей выборки
для задачи регрессии»*. This page gives every step with its formula, as the package computes it;
[Decisions](DECISIONS.md) records why.

## Data

E₀ = {S₁, …, Sₘ}: every object has features X(n) = (x₁, …, xₙ) — quantitative (set I) and nominal
(set J) — and a quantitative target yᵢ. **y is not a feature**: it never enters the distance and is
never rescaled; it enters ε-CIS only through ε, g and r (ADR-008).

## Step 0 — scale unification and the metric

Quantitative features are rescaled with min–max over the objects run:
x′ = (x − min)/(max − min) (a feature without spread maps to 0); nominal codes stay. The metric
follows the dataset type (`distance.metric: auto`, ADR-013):

| Dataset type | Metric |
|---|---|
| heterogeneous | Zhuravlev: ρ = Σ_{j∈I} \|x′ⱼ − y′ⱼ\| + Σ_{j∈J} [xⱼ ≠ yⱼ] |
| quantitative | Euclidean: ρ = √Σ_{j∈I} (x′ⱼ − y′ⱼ)² |
| nominal | Hamming: ρ = Σ_{j∈J} [xⱼ ≠ yⱼ] |

The definition names Zhuravlev for heterogeneous and Euclidean for quantitative data. Distances
are rounded to 10 decimals, so mathematically equal distances and radii tie exactly.

## ε and Step 1

ε = (min y + max y)/k with k an integer ≥ 2 (default 10; reading A = 2:
ε = (max y − min y)/k). ε must be > 0, otherwise ε-CIS is undefined (a usage error). Then, once,
over E₀:

- **g(Sᵢ)** = |{Sⱼ ∈ E₀ : |yᵢ − yⱼ| < ε}| — Sᵢ included, so g ≥ 1 (both sides of the test rounded
  to 10 decimals, ADR-010);
- **r(Sᵢ)** = the distance to the farthest object of that set — the radius of compactness by the
  target (r = 0 when g = 1);
- the priority **1/r(Sᵢ)**; D = E₀, R = ∅.

## Steps 2–6

| Step | What happens |
|---|---|
| 2 | queue = the objects of D with r > 0 by r ascending (1/r descending), equal r by reading T; negative r (blocked) are ignored, r = 0 never enters; an empty queue → Step 7 |
| 3 | Sᵢ = the first object of the queue |
| 4 | L = {Sⱼ ∈ D : ρ(Sⱼ, Sᵢ) < r(Sⱼ) and g(Sⱼ) > 1} — Sᵢ itself is always in L |
| 5a | \|L\| = 1 → D = D \ {Sᵢ}, R = R ∪ {Sᵢ} |
| 5b | \|L\| > 1 → r(Sᵢ) ← −r(Sᵢ) (blocked); every Sⱼ ∈ L \ {Sᵢ}: g(Sⱼ) − 1; g(Sⱼ) = 1 → Sⱼ moves from D to R |
| 6 | back to Step 2 while D holds an object with r > 0 |

Every iteration removes or blocks Sᵢ, so the loop ends after at most m iterations.

**The candidate and the counters.** g counts the object itself, and L requires g > 1. An object with
g = 1 is therefore never in L, and no counter falls below 1. The candidate Sᵢ comes from the queue,
so r(Sᵢ) > 0, and another object is ε-close to it: g(Sᵢ) ≥ 2 as long as Sᵢ is in D. Its distance to
itself is 0, so it is in L in all 16 readings.

**Idle objects.** An object with r = 0 is never a candidate. With the open sphere (C = 1) no distance
is below 0, so an idle object is never in L and stays in D. With the closed sphere (C = 2) it enters
L when it lies at distance 0 from the candidate and g > 1. It can then lose its counter and move to
R. Example: x = (3, 3, 0), y = (5, 2, 8), k = 2: S₂ is idle, and the reading 1121 removes it, while
1111 keeps it. `eps-cis revision2` checks these statements in all 16 readings on 6,000 random
samples and on the sixteen datasets (ADR-040).

## Step 7 — the output

**R** — «селектированных объектов», `result.selected`, shown as "R · selected (removed)"; **D =
E₀ \ R** — «результирующая сокращенная выборка», `result.reduced`, "D · reduced sample". Both are
shown everywhere and written as datasets in the author's layout (ADR-005).

## The worked example

The six objects of the six-object example (k = 10, ε = 925 g, literal reading):

| | S₁ | S₂ | S₃ | S₄ | S₅ | S₆ |
|---|---|---|---|---|---|---|
| y (g) | 4250 | 3400 | 4750 | 4875 | 6000 | 3250 |
| g | 4 | 3 | 3 | 3 | 1 | 2 |
| r | 5.531570711 | 1.735917898 | 5.3140730238 | 5.531570711 | 0 | 1.735917898 |
| Step 2 position | 4 | 1 | 3 | 5 | 6 (never) | 2 |

The queue is S₂ → S₆ → S₃ → S₁ → S₄ (S₂/S₆ and S₁/S₄ are exact ties: each is the other's farthest
ε-neighbour). Iteration 1 selects S₂, L = {S₁, S₂, S₃, S₄}: Step 5b, the counters of S₁, S₃, S₄
drop. Iteration 2 selects S₆, L = {S₁, S₃, S₄, S₆}: Step 5b, S₃ and S₄ fall to 1 and move to R.
Iteration 3 selects S₁, L = {S₁}: Step 5a, S₁ moves to R. No object of D with r > 0 is left:
**R = {S₁, S₃, S₄}, D = {S₂, S₅, S₆}**.

## Readings: the open points

| Switch | Value 1 (literal, default) | Value 2 |
|---|---|---|
| A `epsilon` | `sum`: ε = (min y + max y)/k | `range`: ε = (max y − min y)/k |
| B `blocked_cover` | `dropped`: Step 4 uses the signed r — a blocked object never covers again | `kept`: Step 4 uses \|r\| |
| C `boundary` | `strict`: ρ(Sⱼ, Sᵢ) < r(Sⱼ) | `closed`: ρ(Sⱼ, Sᵢ) ≤ r(Sⱼ) |
| T `tie` | `lower-index`: equal r, the smaller index first | `higher-index` |

A reading is the code of A, B, C, T (`-r 1211`); there are 16. On the six objects they give 7
different sets R; on all 333 penguins |R| ranges from 95 (literal) to 273 — A and B decide most of
it (`eps-cis readings`). The six-object example's *Readings (Switches)* holds the 8 readings with T = 1.

## The 18 cases

The six-object example's *Case Checklist* lists 18 cases — Step 1 and 2 (an object with g = 1, objects in the
queue, an ε-far object inside a sphere, equal r), the iterations (a blocked object skipped, Step 5a,
Step 5b, an ε-far member of L, the farthest ε-neighbour left out by "<", a blocked sphere hidden by
r < 0, counters lowered with and without removal, two removals in one Step 5b, an unprocessed object
removed) and the run (a counter lowered twice, blocked and never-queued objects kept in D, both sets
non-empty). All 18 occur on the six objects; `eps-cis run` lists them with the iteration where each
first occurs.

## Invariants

Beyond the two worked examples (the six-object example and the guide's seven,
[Validation](validation.md)), property-based tests check, for random samples and every reading: Sᵢ ∈ L (|L| = 0 never happens); every iteration removes or blocks Sᵢ; at most m
iterations; every object of D with r > 0 has g ≥ 2 before each iteration (so the condition
g(Sⱼ) > 1 decides only about idle objects, and only under C = 2); R ∩ D = ∅ and R ∪ D = E₀.
