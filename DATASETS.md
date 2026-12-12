# Datasets

## Data statement

All sixteen datasets are public, anonymised benchmark datasets that other authors published
before this work. No new data were collected for this study, and no data about identifiable
persons were used. Ten of the datasets are in this repository. The sources of the other six do
not clearly allow redistribution. For those, `scripts/fetch_datasets.py` downloads each source
from a pinned URL and prepares the files. It checks every source and every file it writes by
SHA-256 (see [Getting the six other datasets](#getting-the-six-other-datasets)).

## The sixteen datasets

The regression set-up is the same for every dataset:

- One quantitative feature of the file is declared as the target y (column *Target*, numbered from
  1 as in the file).
- The target is taken out of the features. It is never rescaled.
- The file's class column is added as one more nominal feature.

|I| and |J| count the quantitative and nominal features after these two steps, so |J|
includes the class. m is the number of objects after preparation.

| Dataset | m | \|I\| | \|J\| | Target (column, unit) | Class column (classes) | In this repository | Licence of the source |
|---|---:|---:|---:|---|---|---|---|
| Auto-MPG | 392 | 6 | 1 | 1 mpg, fuel consumption (miles per gallon) | origin (USA, Europe, Japan) | yes | CC BY 4.0 |
| Cats | 144 | 1 | 1 | 2 Hwt, heart weight (g) | Sex (F, M) | yes | GPL-2 \| GPL-3 |
| College | 777 | 16 | 1 | 8 Outstate, out-of-state tuition (USD) | Private (No, Yes) | no — fetched | copyrighted, copying restricted |
| Glass | 214 | 8 | 1 | 1 RI, refractive index | Type (6 glass types) | yes | CC BY 4.0 |
| Arrhythmia | 420 | 196 | 62 | 7 Q-T interval (ms) | class (12 diagnoses) | yes | CC BY 4.0 |
| Automobile | 159 | 14 | 10 | 24 price (USD) | symboling (−2 … 3) | yes | CC BY 4.0 |
| Contraceptive | 1425 | 1 | 8 | 4 number of children ever born | method used (no-use, long-term, short-term) | yes | CC BY 4.0 |
| Credit | 4037 | 8 | 5 | 12 Amount, credit amount | Status (bad, good) | no — fetched | MIT as packaged; none stated upstream |
| German | 1000 | 6 | 14 | 5 credit amount (DM) | credit risk (good, bad) | yes | CC BY 4.0 |
| Hall-of-Fame | 1320 | 14 | 2 | 4 Runs, career runs | Hall_of_Fame (0, 1, 2) | no — fetched | non-commercial use only |
| Heart | 270 | 5 | 8 | 8 thalach, maximum heart rate (bpm) | heart disease (absent, present) | yes | CC BY 4.0 |
| Hungarian | 261 | 4 | 6 | 8 thalach, maximum heart rate (bpm) | num (<50, >50_1) | yes | CC BY 4.0 |
| Irish | 438 | 1 | 4 | 2 DVRT, verbal reasoning test score | Type_school (primary terminal leaver, secondary, vocational) | no — fetched | owners keep copyright; research use only |
| Penguins | 333 | 3 | 3 | 5 body_mass_g, body mass (g) | species (Adelie, Chinstrap, Gentoo) | yes | CC0 |
| Scat | 91 | 10 | 7 | 11 Mass, scat mass (g) | Species (bobcat, coyote, gray_fox) | no — fetched | GPL ≥ 2 as packaged; original article unconfirmed |
| SA-Heart | 462 | 7 | 2 | 1 sbp, systolic blood pressure (mmHg) | chd (0, 1) | no — fetched | GPL ≥ 2 from a third-party package; none stated upstream |

The dataset files are in `datasets/Quantitative/` (only quantitative features in the file) and
`datasets/Heterogeneous/` (quantitative and nominal features). There is one folder per dataset,
and each holds the same data in two formats, `<name> (m, n, c).csv` and `<name> (m, n, c).dat`:

- The first line holds m, n (features in the file, class not counted) and c (classes).
- Next come the m objects, one per line, with the class last.
- The last line holds the type of each feature: 1 = quantitative, 0 = nominal.

`datasets/default.csv` and `datasets/default.dat` (Penguins (6, 6, 3)) are objects 134, 135, 223,
242, 260 and 322 of Penguins (333, 6, 3), unchanged.

## Sources and preparation

The following rules hold unless a dataset says otherwise:

- Nominal values and classes are replaced by codes 1, 2, … . The codes follow the order in which
  the source declares the values, counting only the values that remain after preparation.
- An object with a missing value (`?` or `NA` in the source) is removed.
- Removing duplicates removes repeated rows (all columns, the class included). The first copy is
  kept.

Where a source was read through a copy, the copy is named; the original source is given first.

| Dataset | Source (version) | Copy the files were prepared from | Preparation |
|---|---|---|---|
| Auto-MPG | UCI Machine Learning Repository, *Auto MPG*, [doi:10.24432/C5859H](https://doi.org/10.24432/C5859H); also on StatLib as *cars* | `auto-mpg.data-original` of the UCI dataset (identical result checked) | 406 objects; the 14 with a missing value removed → 392. The car name is not used. cylinders and model year are kept as quantitative features. |
| Cats | R package MASS 7.3-66, data `cats` (Fisher, 1947) | `cran/MASS` on GitHub, tag 7.3-66, `data/cats.rda` | 144 objects, unchanged. |
| College | R package ISLR 1.4, data `College` (from StatLib, *U.S. News & World Report* 1995) | `cran/ISLR` on GitHub, tag 1.4, `data/College.rda` | 777 objects, unchanged; class `Private`. |
| Glass | UCI, *Glass Identification*, [doi:10.24432/C5WW2P](https://doi.org/10.24432/C5WW2P) | `glass.arff` of `renatopp/arff-datasets` at commit `c59f172` | 214 objects, unchanged. The declared class *vehic wind non-float* does not occur and has no code. |
| Arrhythmia | UCI, *Arrhythmia*, [doi:10.24432/C5BS32](https://doi.org/10.24432/C5BS32) | `arrhythmia.arff`, same copy | 452 objects. Removed in order: the feature J (83 % missing; every feature with more than 30 % missing values is removed), the 32 objects with a missing value → 420, and the 20 features that are constant over the remaining objects. The declared classes 11, 12, 13 and 15 do not occur. |
| Automobile | UCI, *Automobile*, [doi:10.24432/C5B01C](https://doi.org/10.24432/C5B01C) | `autos.arff`, same copy | 205 objects; the 46 with a missing value removed → 159. The feature engine-location is constant afterwards and is removed. The declared class −3 does not occur. |
| Contraceptive | UCI, *Contraceptive Method Choice*, [doi:10.24432/C59W2D](https://doi.org/10.24432/C59W2D) | `cmc.arff`, same copy | 1473 objects; duplicates removed → 1425. |
| Credit | R package modeldata 1.6.0, data `credit_data` (from Gaston Sanchez's CreditScoring repository and Lluís A. Belanche Muñoz's course data) | `cran/modeldata` on GitHub, tag 1.6.0, `data/credit_data.RData` | 4454 objects; the 415 with a missing value removed → 4039; duplicates removed → 4037. |
| German | UCI, *Statlog (German Credit Data)*, [doi:10.24432/C5NC77](https://doi.org/10.24432/C5NC77) | `german.data` of the UCI dataset | 1000 objects. The symbolic values A11, A12, … of each nominal feature are coded 0, 1, … in the order the source lists them. The class stays 1 = good, 2 = bad. In the file, object 270 has credit amount (the target) 998, where the UCI file has 999; every other value equals the source. The file is kept as it was used for all published results. |
| Hall-of-Fame | StatLib *analcatdata* (Simonoff, 2003), data `halloffame` | `analcatdata_halloffame.arff` of `renatopp/arff-datasets` at commit `c59f172` | 1340 objects. The identifier column Player is removed, then the 20 objects with a missing value → 1320. |
| Heart | UCI, *Statlog (Heart)*, [doi:10.24432/C57303](https://doi.org/10.24432/C57303) | `heart.dat` of the UCI dataset | 270 objects, unchanged. The source's codes are kept (sex 0/1, chest pain type 1–4, …; class 1 = absent, 2 = present). |
| Hungarian | UCI, *Heart Disease*, Hungarian part, [doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X) | `heart.h.arff` of `renatopp/arff-datasets` at commit `c59f172` | 294 objects. Removed in order: the features slope (65 % missing), ca (99 %) and thal (90 %), then the 33 objects with a missing value → 261. The declared classes >50_2, >50_3 and >50_4 do not occur. |
| Irish | StatLib, *irish.ed* (Greaney and Kelleghan, 1984) | `irish.arff` of `renatopp/arff-datasets` at commit `c59f172` | 500 objects; the 32 with a missing value removed → 468; duplicates removed → 438. |
| Penguins | R package palmerpenguins 0.1.1 (Horst, Hill and Gorman, 2020) | `cran/palmerpenguins` on GitHub, tag 0.1.1, `inst/extdata/penguins.csv` | 344 objects. The column year is removed, then the 11 objects with a missing value → 333. Codes of island, sex and species follow alphabetical order. |
| Scat | R package caret 7.0-1, data `scat` (Reid, 2015) | `cran/caret` on GitHub, tag 7.0-1, `data/scat.RData` | 110 objects; the 19 with a missing value removed → 91. The feature flat is constant afterwards and is removed. ropey, segmented and scrape are nominal (0 → 1, 1 → 2). |
| SA-Heart | *The Elements of Statistical Learning* data (Rousseauw et al., 1983), R package ElemStatLearn 2015.6.26.2 | `cran/ElemStatLearn` on GitHub, tag 2015.6.26.2, `data/SAheart.RData` | 462 objects, unchanged. famhist Absent → 1, Present → 2; class chd 0 → 1, 1 → 2. |

The sources were first read on 14.11.2026 (German on 05.03.2026, Heart on 16.10.2026). On
12.12.2026 every file was rebuilt from the sources above with the preparation described here:

- Fourteen datasets came out identical byte for byte (all but German and Heart).
- The Heart `.csv` equals the UCI file.
- German equals the UCI file apart from the one value given above.

The licences were read at their sources on 12.12.2026.

## Getting the six other datasets

```
python scripts/fetch_datasets.py            # download, prepare, check and write the six datasets
python scripts/fetch_datasets.py --check    # check all sixteen datasets and the default dataset
```

The script needs only the standard library, numpy and this package, and reads R data files with
its own reader of R's serialization format. It stops with an error when a downloaded source or
a prepared file differs from the SHA-256 it records. It writes the `.csv` and `.dat` files into
`datasets/` and a copy of the `.csv` into the package (`src/eps_cis/data/datasets/`), which carries
every dataset of the folder as a built-in dataset. The package in the repository carries the ten
included datasets and the default dataset; after the script it carries all sixteen. The sources are:

| Dataset | Pinned source |
|---|---|
| College | `https://raw.githubusercontent.com/cran/ISLR/1.4/data/College.rda` |
| Credit | `https://raw.githubusercontent.com/cran/modeldata/1.6.0/data/credit_data.RData` |
| Hall-of-Fame | `https://raw.githubusercontent.com/renatopp/arff-datasets/c59f172882592bb58982cc54d2d3c8a2b57e9b73/statlib/nominal/analcatdata_halloffame.arff` |
| Irish | `https://raw.githubusercontent.com/renatopp/arff-datasets/c59f172882592bb58982cc54d2d3c8a2b57e9b73/statlib/nominal/irish.arff` |
| Scat | `https://raw.githubusercontent.com/cran/caret/7.0-1/data/scat.RData` |
| SA-Heart | `https://raw.githubusercontent.com/cran/ElemStatLearn/2015.6.26.2/data/SAheart.RData` |

These six are left out of the repository for the following reasons:

- **College:** the original StatLib file says the data "may not be downloaded or otherwise copied,
  except solely for the purpose of analysis in connection with the American Statistical
  Association's 1995 Data Analysis Exposition".
- **Hall-of-Fame:** its notice allows use "for scientific, educational and/or noncommercial
  purposes".
- **Irish:** may be "used solely as an example for research on the development of statistical
  methods", and the owners keep the copyright.
- **Credit, Scat and SA-Heart:** each carries a licence from the R package it comes in, but
  nothing from the original source.

Using these datasets for research such as this is within their terms. Redistributing them is not
clearly allowed.

## Licences and attribution

The data files keep the licences of their sources. The MIT licence of this repository covers the
code, not the data.

- **CC BY 4.0** (<https://creativecommons.org/licenses/by/4.0/>): Auto-MPG, Glass, Arrhythmia,
  Automobile, Contraceptive, German, Heart and Hungarian. The files were changed as the section
  above describes. Please cite:
  - Quinlan, R. (1993). Auto MPG [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C5859H
  - German, B. (1987). Glass Identification [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C5WW2P
  - Guvenir, H., Acar, B., Muderrisoglu, H., & Quinlan, R. (1997). Arrhythmia [Dataset]. UCI
    Machine Learning Repository. https://doi.org/10.24432/C5BS32
  - Schlimmer, J. (1985). Automobile [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C5B01C
  - Lim, T. (1999). Contraceptive Method Choice [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C59W2D
  - Hofmann, H. (1994). Statlog (German Credit Data) [Dataset]. UCI Machine Learning Repository.
    https://doi.org/10.24432/C5NC77
  - Statlog (Heart) [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C57303
  - Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI
    Machine Learning Repository. https://doi.org/10.24432/C52P4X. The source asks that
    publications name the principal investigator of each institution. For the Hungarian data
    that is Andras Janosi, M.D., Hungarian Institute of Cardiology, Budapest.
- **GPL-2 | GPL-3:** Cats, from the R package MASS (B. D. Ripley and W. N. Venables; Venables, W. N.
  & Ripley, B. D. (2002), *Modern Applied Statistics with S*, 4th ed., Springer; data from Fisher,
  R. A. (1947), The analysis of covariance method for the relation between a part and the whole,
  *Biometrics* 3, 65–68). The file is distributed under the GPL, version 3, whose text is in
  `datasets/LICENSES/GPL-3.0.txt`.
- **CC0:** Penguins. Horst, A. M., Hill, A. P., & Gorman, K. B. (2020). palmerpenguins: Palmer
  Archipelago (Antarctica) penguin data. https://doi.org/10.5281/zenodo.3960218
- **Not redistributed** (fetched by the script). Please cite:
  - ISLR (James, Witten, Hastie and Tibshirani)
  - modeldata (Kuhn)
  - Simonoff, J. S. (2003). *Analyzing Categorical Data*. Springer
  - Greaney, V. & Kelleghan, T. (1984). *Equality of Opportunity in Irish Schools*
  - Reid, R. E. B. (2015). A morphometric modeling approach to distinguishing among bobcat, coyote
    and gray fox scats. *Wildlife Biology* 21(5), 254–262
  - Rousseauw, J. et al. (1983). *South African Medical Journal* 64, 430–436
