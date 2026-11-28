# ε-CIS — ε-Compactness Instance Selection

**ε-CIS** is the algorithm of the problem statement *«Алгоритм селекции обучающей выборки для
задачи регрессии»* — training-sample selection for **regression**. From a sample E₀ whose objects
carry a quantitative target y it moves objects whose compactness sphere in the target is redundant
to the set **R — "selected (removed)"** — and leaves **D = E₀ \ R — "the reduced sample"**. Every
object Sᵢ gets the number g(Sᵢ) of objects ε-close to it in the target (|yᵢ − yⱼ| < ε, itself
included) and the radius r(Sᵢ) of its compactness sphere — the distance to the farthest of them.

This project implements ε-CIS as a Python library, the `eps-cis` command line, a desktop
application and a portable Windows executable. The Excel workbook
`resources/Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx` is the executable
specification: `eps-cis validate` rebuilds every computed sheet cell by cell — **11,474 checks on
20 sheets, all equal** ([Validation](validation.md)).

!!! warning "Four points of the statement are open — they are switches"
    The formula of ε (**A**: `(min y + max y)/k` as printed, or `(max y − min y)/k`), whether a
    blocked object still covers (**B**), the boundary of the sphere in L (**C**: `<` or `≤`) and
    the order of equal r in Step 2 (**T**) are not fixed by the text. The default is the
    **literal** reading (A = B = C = T = 1); the 16 readings are configurations of the switches,
    and every non-literal one is flagged (⚠) in the command line, the desktop application and every
    export ([The algorithm](algorithm.md#readings-the-open-points), ADR-003).

!!! note "Which set is the training sample?"
    The text calls R "removed" in Step 1 and "selected" in its goal and Step 7, and D = E₀ \ R
    "the reduced sample". Both sets are shown everywhere (`result.selected`, `result.reduced`);
    [R and D as training samples](evaluation.md) is the evidence for the article's choice.

## In one paragraph

ε = (min y + max y)/k with an integer k ≥ 2 (default 10). Every object gets g(Sᵢ), the objects
within ε of it in the target, and r(Sᵢ), the largest distance ρ from it to one of them; its
priority is 1/r. ε-CIS visits the objects of D with r > 0 by increasing r. For the visited Sᵢ it
collects L — the objects of D whose sphere holds Sᵢ (ρ(Sⱼ, Sᵢ) < r(Sⱼ)) and whose counter is above
1. If L is Sᵢ alone, Sᵢ moves to R (Step 5a). Otherwise Sᵢ is blocked (r ← −r) and every other
member of L loses 1 from its counter; a member whose counter falls to 1 moves to R (Step 5b).
When no object of D with r > 0 is left, R and D = E₀ \ R are the result.

## The default experiment

The default dataset `datasets/default.dat` (and `.csv`) is **Penguins (6, 6, 3)** — objects 134,
135, 223, 242, 260 and 322 of Penguins (333, 6, 3), the six objects of the workbook, with the
target body mass (g) and the species as the sixth feature. All 18 cases of the algorithm occur.

```text
> eps-cis run --brief
Penguins (6, 6, 3)  (m = 6, n = 6, heterogeneous)  ·  target y body mass (g)  ·  k = 10, ε = 925
readings A=1 B=1 C=1 T=1 (literal)  ·  normalizer minmax  ·  metric zhuravlev (auto · heterogeneous dataset)

Step 2 queue order: S₂ → S₆ → S₃ → S₁ → S₄
iterations: 3
R · selected (removed):            3   {S₁, S₃, S₄}
D = E₀ \ R · reduced sample:       3   {S₂, S₅, S₆}
cases: 18 of 18 occur
```

The full version runs beside it: on all 333 penguins the literal reading puts 95 objects in R and
238 in D after 239 iterations (`eps-cis run penguins-333`, `configs/penguins-333.yaml`).

## Where to go next

- [The algorithm](algorithm.md) — every step with its formula, the readings, the cases.
- [Visualizations](visualizations.md) — every figure from the data to the result.
- [Command line](cli.md) and [Desktop application](gui.md) — how to run it.
- [Configuration](configuration.md) and [Datasets](datasets.md) — what can be changed.
- [Architecture](architecture.md) and [Extending](extending.md) — how it is built.
- [Validation](validation.md) and [Exporting](exporting.md) — the specification and the outputs.
- [R and D as training samples](evaluation.md) and [The article](article.md) — the evidence.
- [Decisions](DECISIONS.md) — every decision that shapes the numbers.
