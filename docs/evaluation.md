# R and D as training samples

The definition does not say which of R and D is the training sample, nor how a selection is
judged. `eps-cis evaluate` measures both as training samples of k-NN regression, next to random
subsets of the same size and the established methods of the literature (ADR-028, ADR-030):

```text
eps-cis evaluate penguins-333                    # 1-NN, 10 folds, 100 draws, seed 0
eps-cis evaluate penguins-333 --baselines all    # with the eight baselines
eps-cis evaluate --every-dataset -o exports/evaluation
```

## The design

| Part | What predicts what |
|---|---|
| in-sample | ε-CIS on E₀; R predicts D and D predicts R; random subsets of E₀ of the size of R (of D) predict their complement, 100 draws; E₀ is predicted leave-one-out; a baseline's kept objects predict its removed ones |
| cross-validated | 10 folds; for every fold V, ε-CIS runs on the other folds T (Step 0 fitted on T, ε from y of T); R_T, D_T, random subsets of T of their sizes, every baseline's subset of T and T itself predict V; predictions are pooled over the folds |

The rule is the mean target of the `--neighbours` nearest training objects (default 1) under the
metric of the run, equal distances to the smaller index; the measures are MAE, RMSE and R².
"Random ≥ R" counts the draws, of 100, that do at least as well as R. One seed drives everything
through independent streams, so the number of draws never changes the folds.

## Results on the dataset folder

Cross-validated MAE relative to that of all objects of T (1 = as good as T; below 1 = better),
literal reading, k = 10 — the numbers of `eps-cis article` (T12, `numbers.json`):

| Dataset | m | \|R\|/m | \|D\|/m | R | D | random ≥ R | random ≥ D | best baseline (share kept) |
|---|---|---|---|---|---|---|---|---|
| Arrhythmia (420, 258, 12) | 420 | 0.08 | 0.92 | 3.227 | 0.953 | 100 | 0 | DiscENN 0.941 (0.66) |
| Auto-MPG-Origin (392, 7, 3) | 392 | 0.46 | 0.54 | 1.483 | 1.250 | 100 | 100 | DROP3-RE 0.967 (0.79) |
| Automobile (159, 24, 6) | 159 | 0.33 | 0.67 | 1.979 | 1.286 | 100 | 100 | RegENN 1.000 (1.00) |
| Cats (144, 2, 2) | 144 | 0.26 | 0.74 | 1.185 | 1.004 | 100 | 98 | DROP2-RE 0.895 (0.73) |
| College-Private (777, 17, 2) | 777 | 0.53 | 0.47 | 1.164 | 0.979 | 100 | 0 | DiscENN 0.970 (0.49) |
| Contraceptive-Method (1425, 9, 3) | 1425 | 0.45 | 0.55 | 1.135 | 1.032 | 100 | 58 | DiscENN 0.984 (0.63) |
| Credit-Data (4037, 13, 2) | 4037 | 0.30 | 0.70 | 1.418 | 0.975 | 100 | 0 | DiscENN 0.975 (0.59) |
| German (1000, 20, 2) | 1000 | 0.31 | 0.69 | 1.557 | 1.020 | 100 | 9 | RegENN 0.994 (0.99) |
| Glass (214, 9, 6) | 214 | 0.01 | 0.99 | 6.071 | 0.994 | 100 | 18 | RegENN 0.967 (0.98) |
| Hall-of-Fame (1320, 16, 3) | 1320 | 0.50 | 0.50 | 1.490 | 1.584 | 100 | 100 | RegENN 1.000 (1.00) |
| Heart Disease (270, 13, 2) | 270 | 0.25 | 0.75 | 1.341 | 1.025 | 100 | 34 | DiscENN 0.945 (0.47) |
| Heart-Disease-Hungarian (261, 10, 2) | 261 | 0.29 | 0.71 | 1.178 | 0.905 | 100 | 0 | DiscENN 0.920 (0.28) |
| Irish-Education (438, 5, 3) | 438 | 0.23 | 0.77 | 1.485 | 0.928 | 100 | 1 | DiscENN 0.858 (0.36) |
| Penguins (333, 6, 3) | 333 | 0.29 | 0.71 | 1.442 | 1.149 | 100 | 100 | DiscENN 0.904 (0.50) |
| Scat (91, 17, 3) | 91 | 0.44 | 0.56 | 1.320 | 1.216 | 99 | 93 | RegENN 0.979 (1.00) |
| South-African-Heart (462, 9, 2) | 462 | 0.15 | 0.85 | 1.800 | 0.975 | 100 | 10 | DiscENN 0.890 (0.37) |

| Training sample | Median MAE ratio | Below 1 on | Best on | Median share kept |
|---|---|---|---|---|
| R | 1.463 | 0 | 0 | 0.30 |
| D | 1.012 | 7 | 1 | 0.70 |
| RegENN | 0.999 | 8 | 5 | 1.00 |
| RegCNN | 1.041 | 2 | 0 | 0.82 |
| DiscENN | 0.973 | 10 | 8 | 0.61 |
| DROP2-RE | 0.999 | 9 | 1 | 0.71 |
| DROP3-RE | 0.998 | 9 | 1 | 0.71 |
| DROP2-RT | 1.068 | 0 | 0 | 0.45 |
| DROP3-RT | 1.054 | 0 | 0 | 0.45 |

*Best on* counts the datasets where a sample has the lowest MAE among R, D and the seven baselines.
The shares of the baselines are the mean training size over the folds relative to T.

![Cross-validated MAE relative to all objects on all 333 penguins](images/figures/evaluation.png)

*All 333 penguins: R, D, the 5–95 % band of random subsets of their sizes and the seven
baselines of the article (`eps-cis evaluate penguins-333 --baselines all -o …` before CRDISA
joined, ADR-039). Figure F08 of the article shows every dataset.*

## Reading the results

- **R is not a training sample.** It predicts worse than all objects on every dataset (median
  ratio 1.46), and random subsets of its size do at least as well in at least 99 of 100 draws.
  R is what ε-CIS removes.
- **D, the reduced sample, comes close to all objects**: median ratio 1.01 with 70 % of the
  objects, below 1 on 7 of 16 datasets. Random subsets of its size do at least as well in at most
  10 of 100 draws on 7 datasets (Arrhythmia, College-Private, Credit-Data, German,
  Heart-Disease-Hungarian, Irish-Education, South-African-Heart) and in at least 93 on 6
  (Auto-MPG-Origin, Automobile, Cats, Hall-of-Fame, Penguins, Scat).
- **The baselines.** DiscENN is the strongest (median 0.973 with 61 % of the objects); DROP2-RE and
  DROP3-RE match all objects with 71 %; RegENN with α = 5 rarely removes anything (median share
  1.00), so its "best" on Automobile and Hall-of-Fame means it kept every object; DROP-RT keeps 45 %
  at a cost of 5–7 %.
- **The Cats exception**: random subsets beat all of T because of tied distances in a file ordered
  by the target — see [The article](article.md#threats-to-validity).

## In-sample: the removed objects are the hard ones

In-sample (T11, `evaluation.<id>.in_sample` in `numbers.json`) D predicts the very objects ε-CIS
moved to R. It does so worse than all objects predict themselves leave-one-out (median MAE ratio
1.47; from 1.08 on Heart-Disease-Hungarian to 6.93 on Glass), and random subsets of D's size
predict their own complements at least as well in at least 99 of 100 draws on 15 datasets (80 on
Heart-Disease-Hungarian). The objects ε-CIS removes are therefore harder to predict from what it
keeps than objects removed at random: their spheres are redundant in the target, not in the
1-NN sense. On unseen objects (cross-validated) D still does about as well as all objects.
