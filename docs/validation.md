# Validation

The six-object example `resources/Experiments/ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx` is the
specification (ADR-001). `eps-cis validate` reads its inputs — the source rows of the six objects
on *Dataset*, k and the readings on *Parameters*, the 333 objects of *Source Dataset (333)* — runs
ε-CIS and rebuilds every computed sheet **cell by cell at the six-object example's own coordinates**, with
its own text and rounding (`TEXT(…, "0.00")`, halves up), and compares each cell with the cached
value (tolerance 1e-9; `#N/A` chart gaps as "point absent").

The comparison is complete: a formula cell of a validated sheet that the package does not rebuild
is itself a failed check. It is not lenient either: with another reading (e.g. `1211`) hundreds of
checks fail.

```text
> eps-cis validate
Example: ε-CIS algorithm Penguins (6, 6) - Opus 5.5.xlsx
  ✓ Parameters                      9 checks     0 failed
  ✓ Object Selection               36 checks     0 failed
  ✓ Source Dataset (333)          333 checks     0 failed
  ✓ Dataset                       121 checks     0 failed
  ✓ Normalized Dataset             62 checks     0 failed
  ✓ Zhuravlev Distances           108 checks     0 failed
  ✓ Sorted Neighbors              276 checks     0 failed
  ✓ ε-CIS Characteristics         150 checks     0 failed
  ✓ Hyperspheres (Step 1)         120 checks     0 failed
  ✓ Priority Queue                 52 checks     0 failed
  ✓ ε-CIS Iterations              895 checks     0 failed
  ✓ Hyperspheres (Iterations)     331 checks     0 failed
  ✓ ε-CIS Trace                   394 checks     0 failed
  ✓ Case Checklist                 89 checks     0 failed
  ✓ Output (R and D)               88 checks     0 failed
  ✓ Charts                         79 checks     0 failed
  ✓ Readings (Switches)           107 checks     0 failed
  ✓ Full Dataset Run (333)        533 checks     0 failed
  ✓ Validation                    166 checks     0 failed
  ✓ Hypersphere Data            7,525 checks     0 failed
11,474 checks on 20 sheets, all passed
```

| Sheet | What is checked |
|---|---|
| *Parameters* | m, min y, max y, the k check, both ε formulas, the ε in use, the reading status |
| *Object Selection* | the live table of the chosen objects (the random search itself cannot be repeated) |
| *Dataset*, *Normalized Dataset* | the values, types, the three views; x′, min and max |
| *Zhuravlev Distances*, *Sorted Neighbors* | ρ, ρ_I, ρ_J; the ranks and every object's neighbour block |
| *ε-CIS Characteristics*, *Priority Queue* | g, r, the farthest ε-neighbour, 1/r, the positions, N and M; the order and its criteria |
| *ε-CIS Iterations*, *ε-CIS Trace* | every row of every iteration block (stop blocks included), the state matrices, every object's history |
| *Hyperspheres (Step 1)*, *(Iterations)*, *Hypersphere Data* | sphere contents, radial diagrams, strips, ε-windows, iteration circles (ADR-022) |
| *Case Checklist*, *Output (R and D)* | the 18 cases with their first iteration and per-iteration flags; R, D and their composition |
| *Charts* | the chart data and the 2-D map coordinates (classical MDS oriented by y, ADR-023) |
| *Readings (Switches)*, *Full Dataset Run (333)* | the 8 readings on the six objects; the k sweep under both formulas and the 8 readings on all 333 objects |
| *Validation* | the six-object example's own 41 checks |

The golden tests (`tests/golden/test_example.py`) assert every sheet; `test_full_dataset.py`
repeats *Full Dataset Run (333)* from the dataset folder's own Penguins (333, 6, 3).

## The step-by-step guide

The guide in `resources/Interpretation/` is the second oracle. Its worked example — seven
penguins with bill and flipper length, island and sex, y = body mass, k = 10 — is reproduced
exactly by `tests/golden/test_guide.py`: ε = 800 g, the rescaled features, every distance, g, r,
1/r, the queue S₂ → S₃ → S₄ → S₅ → S₆ → S₇, the four rounds (5b, 5b, 5b with S₆ and S₇ to R, 5a),
the counters after every round, R = {S₅, S₆, S₇} and D = {S₁, S₂, S₃, S₄}, and the results of the
eight readings A B C and of T = 2. The continuous integration runs `eps-cis validate` after the
tests.
