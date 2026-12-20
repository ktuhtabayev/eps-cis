# Datasets

## The regression set-up

A dataset is a lab file plus a declared target (ADR-008): a quantitative feature of the file,
numbered 1-based as in the family's `ReadMe.txt`. The target is taken out of X — it is never a
feature and never rescaled; the file's class column becomes the last nominal feature
(`class_as_feature: true`, the six-object example's x₆ = species) or is dropped. The dataset type
(quantitative, nominal, heterogeneous) is decided after this, and `distance.metric: auto` takes
the metric from it.

## The folder

```text
datasets/
  default.dat, default.csv     Penguins (6, 6, 3): objects 134, 135, 223, 242, 260, 322 of
                               Penguins (333, 6, 3), line for line — the six-object example
  Quantitative/<Family>/       files whose features are all quantitative
  Heterogeneous/<Family>/      quantitative and nominal
  Datasets-Tree.txt            the author's description of the folder
```

Every family holds the recommended `.csv`/`.dat` pair of the author's dataset folder, copied byte
for byte, and its `ReadMe.txt` (ADR-009). `eps-cis data check` verifies that both files hold the
same data, that the header (m, n, c) matches the file name, that the type flags match the type
folder, that the target is declared and quantitative, and that both files follow the author's
conventions byte for byte. `EPS_CIS_DATASETS` points to another folder.

| Dataset | Folder | m | n | \|I\| | \|J\| | Target y | y range | Metric |
|---|---|---|---|---|---|---|---|---|
| Penguins (6, 6, 3) | datasets/default | 6 | 6 | 3 | 3 | 5 body_mass_g (g) | 3250 – 6000 | Zhuravlev |
| Auto-MPG-Origin (392, 7, 3) | Quantitative/Auto-MPG-Origin | 392 | 7 | 6 | 1 | 1 mpg | 9 – 46.6 | Zhuravlev |
| Cats (144, 2, 2) | Quantitative/Cats | 144 | 2 | 1 | 1 | 2 Hwt (g) | 6.3 – 20.5 | Zhuravlev |
| College-Private (777, 17, 2) | Quantitative/College-Private | 777 | 17 | 16 | 1 | 8 Outstate (USD) | 2340 – 21700 | Zhuravlev |
| Glass (214, 9, 6) | Quantitative/Glass | 214 | 9 | 8 | 1 | 1 RI | 1.51115 – 1.53393 | Zhuravlev |
| Arrhythmia (420, 258, 12) | Heterogeneous/Arrhythmia | 420 | 258 | 196 | 62 | 7 Q-T interval (ms) | 232 – 509 | Zhuravlev |
| Automobile (159, 24, 6) | Heterogeneous/Automobile | 159 | 24 | 14 | 10 | 24 price (USD) | 5118 – 35056 | Zhuravlev |
| Contraceptive-Method (1425, 9, 3) | Heterogeneous/Contraceptive-Method | 1425 | 9 | 1 | 8 | 4 children ever born | 0 – 16 | Zhuravlev |
| Credit-Data (4037, 13, 2) | Heterogeneous/Credit-Data | 4037 | 13 | 8 | 5 | 12 Amount | 100 – 4500 | Zhuravlev |
| German (1000, 20, 2) | Heterogeneous/German | 1000 | 20 | 6 | 14 | 5 credit amount (DM) | 250 – 18424 | Zhuravlev |
| Hall-of-Fame (1320, 16, 3) | Heterogeneous/Hall-of-Fame | 1320 | 16 | 14 | 2 | 4 Runs | 20 – 2246 | Zhuravlev |
| Heart Disease (270, 13, 2) | Heterogeneous/Heart-Disease | 270 | 13 | 5 | 8 | 8 thalach (bpm) | 71 – 202 | Zhuravlev |
| Heart-Disease-Hungarian (261, 10, 2) | Heterogeneous/Heart-Disease-Hungarian | 261 | 10 | 4 | 6 | 8 thalach (bpm) | 82 – 190 | Zhuravlev |
| Irish-Education (438, 5, 3) | Heterogeneous/Irish-Education | 438 | 5 | 1 | 4 | 2 DVRT | 65 – 140 | Zhuravlev |
| Penguins (333, 6, 3) | Heterogeneous/Penguins | 333 | 6 | 3 | 3 | 5 body_mass_g (g) | 2700 – 6300 | Zhuravlev |
| Scat (91, 17, 3) | Heterogeneous/Scat | 91 | 17 | 10 | 7 | 11 Mass (g) | 0.94 – 53.7 | Zhuravlev |
| South-African-Heart (462, 9, 2) | Heterogeneous/South-African-Heart | 462 | 9 | 7 | 2 | 1 sbp (mmHg) | 101 – 218 | Zhuravlev |

n, |I| and |J| are counted after the set-up; with the class kept every dataset is heterogeneous,
so the Zhuravlev metric applies. With `--drop-class` the four datasets of `Quantitative/` become
quantitative and are measured with the Euclidean metric.

**How the datasets were chosen.** Every `ReadMe.txt` of the author's folder was read and every
candidate target checked in its file: a measured outcome with many values; no feature computed
from it nor it from them (e.g. in Hall-of-Fame batting average and slugging come from hits and
at-bats, so only Runs qualifies); the class — kept as a feature — not derived from it or from a
removed column (which excluded e.g. Birth-Weight). The decision and the list are ADR-009. The
sources of the class columns were read again for the second round: Automobile's class does start
from its target, the price, and seven more datasets are flagged as a caution (ADR-042;
`DATASETS.md`, *The class columns and the target*).

## Formats and conventions

| Format | Reads |
|---|---|
| `extended` | the author's lab layout: `m n c`, m rows of n features and the class, n type flags |
| `eps-cis-example` | the *Dataset* sheet of the six-object example (S₁ … S₆, x₁ … x₆, y) |
| `csv`, `xlsx`, `parquet` | a table with a header row; `--target` names the column |

The writer reproduces the author's conventions byte for byte: `.csv` with CRLF, a padded first
row, integral values without a point and an empty cell after the type flags; `.dat` with LF and
every value as a decimal — and, for two older files (German, Heart Disease), the earlier `.dat`
dialect with CRLF and integral values without a point. A test rewrites every file of the folder.
Missing values are errors.

## Built in

The package carries the `.csv` file of every dataset and the default dataset (`penguins-6`), so an
installed package and the executable work without the project: `eps-cis data list` shows the ids;
`builtin:<id>` names a built-in copy explicitly.
