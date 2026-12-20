# Command line

`eps-cis` (also `python -m eps_cis`) runs ε-CIS, its analyses, the validation and the exports
(ADR-024). It prints the same tables as the exports and the desktop application.

```text
eps-cis run                               # the six-object example: R = {S₁, S₃, S₄}
eps-cis run penguins-333 --brief          # all 333 penguins: |R| = 95, |D| = 238
eps-cis run -r 1211 --save --export all   # another reading (⚠), saved and exported
eps-cis spheres --object S1 -f s1.png     # Step 1 as the sphere of S₁
eps-cis spheres --iteration 2             # iteration 2 as spheres
eps-cis readings                          # all 16 readings A B C T
eps-cis sweep penguins-333 -k 2-40        # |R| and |D| against k, both ε formulas
eps-cis evaluate penguins-333 --baselines all
eps-cis evaluate --every-dataset -o exports/evaluation
eps-cis validate                          # every computed sheet of the six-object example
eps-cis article                           # the article's material into exports/article/
eps-cis revision                          # the revision's experiments into exports/revision/
eps-cis revision2 -j 4                    # the second round's analyses into exports/revision2/
eps-cis gui                               # the desktop application
```

## Options shared by the runs

| Option | Meaning |
|---|---|
| `DATASET` | an id (`penguins-333`), a name, `builtin:<id>` or a file; default: the six objects |
| `-c FILE` | a configuration (YAML, TOML, JSON) |
| `-k K` | the divisor of ε (an integer ≥ 2) |
| `-r CODE` | the readings A B C T (`1111` literal; anything else is flagged ⚠) |
| `--target T` | the target: a 1-based feature number or a column name |
| `--drop-class` | drop the file's class column instead of keeping it as a feature |
| `-v`, `-vv` | log output |

## Commands

| Command | What it does |
|---|---|
| `run` | ε, Step 1, the queue, the iterations, R and D, the 18 cases; `--brief`, `--all`, `--save` (a run folder), `--export FORMATS -o FOLDER` |
| `spheres` | the spheres of Step 1 (table and strips), `--object S1`, `--iteration t`; `-f` writes the figure |
| `readings` | the 16 readings on one dataset |
| `sweep` | the k sweep (`-k 2-40` or `-k 2,5,10`), `-f` writes the figure |
| `evaluate` | R and D as training samples (ADR-028): `--neighbours`, `--folds`, `--draws`, `--seed`, `--baselines none|all|names`, several datasets or `--every-dataset`, `-o` writes the tables and the figure |
| `validate` | the six-object example check (exit 1 on a failure) |
| `article` | the article's tables, figures and numbers (ADR-029); `--datasets`, `--draws` |
| `revision` | the revision's grid, timing and outputs (ADR-035); `--parts`, `--stages`, `--datasets`, `--seeds`, `--workers` |
| `revision2` | the second round (ADR-040): replays the saved cells of `revision` without changing them, checks the theory, measures memory, writes the supplement, the figure, `numbers.json` and the report; `--parts replay,theory,memory,outputs`, `--datasets`, `--seeds`, `--workers` |
| `runs`, `export RUN` | list saved run folders; repeat one (refused when its files changed) and export it |
| `data list`, `data check`, `data info` | the dataset folder, its checks (exit 1 on a failure), one dataset |
| `config show`, `config init`, `config check` | the defaults, the project's configurations, a file |
| `plugins` | normalizers, metrics, formats, baselines, built-in datasets |
| `gui` | the desktop application |

Exit codes: 0 success, 1 a failed check, 2 a usage error (one line on stderr). Output is UTF-8 on
every Windows code page; colours appear on a terminal only and never with `NO_COLOR`.
