# Configuration

One `ExperimentConfig` describes a run completely (ADR-018). Files are YAML, TOML or JSON; unknown
keys are errors; a YAML or TOML file starts with a header that names the preset and k and flags
every non-literal reading (⚠). The SHA-256 of the canonical JSON form identifies a configuration
in run folders and in the article's `numbers.json`.

`configs/default.yaml` (the six-object example's experiment) and `configs/penguins-333.yaml` (the full
version) are written by the package (`eps-cis config init`):

```yaml
# eps-cis experiment configuration (ε-Compactness Instance Selection, ε-CIS)
# preset: literal  ·  k = 10

schema_version: 1
name: eps-cis-penguins-333
dataset:
  path: penguins-333          # an id, a name, builtin:<id>, a file — null: the six objects
  format: auto
  target: null                # null: the declared target; or a 1-based feature number / column
  class_as_feature: true      # the file's class becomes a nominal feature
preprocessing:
  normalizer: {name: minmax, params: {}}
distance:
  metric: {name: auto, params: {}}     # Zhuravlev / Euclidean / Hamming by dataset type
  features: auto
  decimals: 10
eps_cis:
  k: 10                       # ε = (min y + max y)/k, an integer ≥ 2
  readings:
    epsilon: sum              # A: sum | range
    blocked_cover: dropped    # B: dropped | kept
    boundary: strict          # C: strict | closed
    tie: lower-index          # T: lower-index | higher-index
output:
  runs_dir: runs
  dataset_formats: [dat, csv]
```

## Sections

| Key | Meaning |
|---|---|
| `dataset.path` | the dataset; relative files are taken against the configuration's folder |
| `dataset.target` | the target y: a 1-based feature number of a lab file (its ReadMe's numbering), or a table's column |
| `dataset.class_as_feature` | keep the file's class as the last nominal feature (default) or drop it — this decides the dataset type and so the metric |
| `preprocessing.normalizer` | Step 0's scale unification (`eps-cis plugins` lists them) |
| `distance.metric` | `auto` or a metric by name, with its parameters |
| `distance.type_metrics` | the metric `auto` chooses for each dataset type |
| `eps_cis.k` | the divisor of ε (≥ 2) |
| `eps_cis.readings` | the four switches A, B, C, T ([The algorithm](algorithm.md#readings-the-open-points)) |

## From the command line

Every command that runs ε-CIS takes `-c FILE`, `-k K`, `-r CODE` (the readings A B C T, e.g.
`1211`), `--target` and `--drop-class`; they override the file:

```text
eps-cis run penguins-333 -k 5 -r 2111
eps-cis config check configs/penguins-333.yaml
eps-cis config show
```

The evaluation's settings (neighbours, folds, draws, seed, baselines) are options of
`eps-cis evaluate`, not part of the configuration (ADR-028).
