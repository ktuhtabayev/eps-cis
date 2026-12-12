# Desktop application

`eps-cis gui` (or `eps-cis-gui`, or the portable `eps-cis-gui.exe`) opens the desktop application
(PySide6, the extra `[gui]`). It computes nothing itself: every page calls the services the
command line uses and shows their tables and figures (ADR-025).

```text
pip install -e ".[gui]"
eps-cis gui                          # the six objects of the six-object example
eps-cis-gui penguins-333 --theme dark
eps-cis-gui --config configs/penguins-333.yaml
```

![The Results page](images/gui/results-characteristics.png)

## Pages

| Page | What it does |
|---|---|
| 1 Dataset | a dataset of the folder, a built-in one or a file (lab `.csv`/`.dat`, CSV or Excel table, Parquet); the target y (declared, or another quantitative feature; a table's last column by default) and whether the class is a feature; the objects coloured like the six-object example's *Dataset* |
| 2 Configure | k, the four readings A, B, C, T (a non-literal reading is flagged ⚠), the normalizer, the metric with its parameters; open and save configuration files |
| 3 Run | ε-CIS in the background (F5), the summary: ε, iterations, \|R\|, \|D\|, the cases |
| 4 Results | every table of the six-object example (Step 0, Step 1, the queue, every iteration, the trace, the 18 cases, R and D, the composition, the 2-D map, the readings, the k sweep), the figures, and the hypersphere explorer |
| 5 Readings | the 16 readings and the k sweep on the dataset |
| 6 Training samples | R and D as k-NN training samples with random subsets and the baselines, in-sample and cross-validated; *Save tables…* writes what `eps-cis evaluate -o` writes |
| 7 Export | every export format into a folder, R and D as datasets |

![Iteration 2 in the hypersphere explorer](images/gui/results-spheres-iteration.png)

The **hypersphere explorer** steps through the objects (Step 1: the sphere of influence of each
object, its ε-neighbours and the ε-far objects inside it) and through the iterations (the
selected Sᵢ in the centre, every sphere that holds it in gold — they form L —, blocked spheres
dotted), or plays them; double-click an object or an iteration in any table to open it there.

Tables colour their headers by what a column holds and their cells by what they mean (R, D, Sᵢ, a
member of L, a lowered counter …), with a legend under the table; hovering a cell shows its exact
value. The status bar shows the dataset, k, the reading and |R|, |D|.

| | |
|---|---|
| ![Dataset](images/gui/dataset.png) | ![Configure](images/gui/configure.png) |
| ![Readings](images/gui/readings.png) | ![Training samples](images/gui/training-samples.png) |
| ![R and D](images/gui/results-output.png) | ![Dark theme](images/gui/dark-results-characteristics.png) |

## Keyboard and view

| Key | Action |
|---|---|
| F5 | run ε-CIS |
| Ctrl+1 … Ctrl+7 | the pages |
| Ctrl++ / Ctrl+− / Ctrl+0 | zoom (85–175 %) |
| View → Theme | light, dark or the system's |
| Help → Documentation | this documentation (offline in the executable) |

The theme, the zoom and the window's size and place are kept per user under `eps-cis` /
`eps-cis-gui`; the tests and the self-test use their own settings file.

## Self-test

`eps-cis-gui --self-test [REPORT]` runs the application without a user: it opens the default
dataset, applies both themes and a zoom step, runs ε-CIS (it must give R = {S₁, S₃, S₄} and
D = {S₂, S₅, S₆}), fills every results table, draws a figure, steps the explorer through objects
and iterations, compares the 16 readings and a short k sweep, runs a short evaluation, writes
every export format and — in the executable — finds the offline documentation. It prints one line
per check and exits with 1 if any fails; the build of the executable runs it (ADR-026).
