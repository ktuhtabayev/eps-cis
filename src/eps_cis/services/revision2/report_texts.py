"""The words of REVISION2_REPORT.md (ADR-040).

A mark such as ``{r across.k1.D_1111.median_ratio}`` is replaced by the value of that name in
``numbers.json``; the first word says how the value is shown (see
:class:`~eps_cis.services.revision2.report.Filler`). A record starts with ``@`` and has one
``field: text`` per entry; a text may run over several lines.
"""

from __future__ import annotations

INTRODUCTION = """\
# Second round: what was added and what it shows

This report covers the second review round. It says what was added, what the results show and what
the manuscript should change.

Every result comes from `numbers.json`. The names in this font are its entries; `*` stands for any
part of a name. The old values in Section 6 are quoted from the first revised manuscript.

* T is the whole training part of a fold. D is the reduced sample.
* D 1111 is D of the basic variant. D 2111 is D of the variant with the range threshold. Both use
  p = 10.
* The ratio is the MAE of a sample divided by the MAE of T. Below 1 is better than T.
* k is the number of neighbours of the prediction.
* Tables S1, S2, … are in `SUPPLEMENT.md`. The tables of the paper are `tables/table2.*` and
  `tables/table_cost.*`.
"""

PARTS = """\
@ 1
what: 95 % confidence intervals that allow for dependent repetitions
where: {t s_intervals_k1} to {t s_across}; `folds.*`, `interval_counts.*`, `across.*`
for: Reviewer 3: 17, 24, 30

@ 2
what: MAE, RMSE, share kept and random subsets for every dataset and k
where: {t s_datasets_k1} to {t s_datasets_k9}; `dataset.*`
for: Reviewer 3: 18, 25

@ 3
what: Where every class label comes from, and the comparison without the class
where: {t s_classes} to {t s_class_tests}; `DATASETS.md`; `class.*`, `no_class.*`
for: Reviewer 3: 19, 26

@ 4
what: Step 0, selection, prediction and total: wall time, CPU time, peak memory, growth with m
where: {t s_cost_wall} to {t s_scaling}; `tables/table_cost.*`; `cost.*`, `scaling.*`
for: Reviewer 1: memory; Reviewer 3: 20, 27

@ 5
what: Friedman from unrounded ranks, two-sided Wilcoxon tests, a new Table 2, empty samples
where: {t s_friedman} to {t s_pairs}; {t s_fallbacks} to {t s_fallback_tests}; `tables/table2.*`; \
`friedman.*`, `pair.*`, `table2.*`, `empty_sample.*`
for: Reviewer 1: Table 2; Reviewer 2: 14 and the new point; Reviewer 3: 28 and two new points

@ 6
what: The rule for ties at the k-th neighbour, its test, and how often it matters
where: {t s_ties}; `ties.*`
for: Reviewer 3: 29

@ 7
what: When the candidate is in L, idle objects under C2, the floor of the counter
where: {t s_conditions}, {t s_idle}; `theory.*`, `idle.*`
for: Reviewer 1: Algorithm 1; Reviewer 3: the new point on Section 3

@ 8
what: The failure mode by target decile, and an exploratory quota per decile
where: {t s_thinned} to {t s_quota_summary}; `failure.*`, `thinned.*`, `quota.*`
for: Reviewer 1: failure mode

@ 9
what: Figure 1 at print size, in two versions
where: `figures/figure1.*`, `figures/figure1_ci.*`
for: Reviewer 1: Figure 1

@ 10
what: README, documentation, CHANGELOG, decisions, citation files
where: `README.md`, `docs/`, `CITATION.cff`, `.zenodo.json`
for: Reviewer 1: framing; Reviewer 3: title

"""

COMMANDS = """\
Everything comes from one command, `eps-cis revision2`. It can be stopped and started again. The
parts ran like this:

| Command | What it did | Time |
|---|---|---:|
| `{n runs.jobs.command}` | {n runs.jobs.count} jobs: the replay of the fold results and the \
checks \
of the theory, {n runs.jobs.workers} processes | {f1 runs.jobs.minutes} min |
| `{n runs.memory.command}` | time and memory of each selection alone, one thread, nothing else \
running | {f1 runs.memory.minutes} min |
| `eps-cis revision2 --parts outputs` | the tables, figures, numbers and this report | below 1 min |

Round 1 saved the errors per seed. It did not save them per fold, and it saved no selection. The
intervals, the ties, the deciles and the quota need them. So the folds of round 1 were run again
with the same code, seeds and folds. Every value that round 1 had saved was compared with the new
one: {thousands replay.values_compared} values, and all are equal.
"""

RESULTS = """\
### 3.1 Confidence intervals

* Each interval uses the 100 folds of a dataset (10 seeds × 10 folds). The corrected resampled t
  interval multiplies the variance by 1/100 + n_test/n_train. The naive interval uses 1/100.
* The corrected interval is an approximation. It is the usual one for repeated cross-validation.
* With one neighbour, the interval of the MAE difference between D 1111 and T lies below 0 on
  {n interval_counts.k1.D_1111.below} dataset ({x below_k1_1111}), contains 0 on
  {n interval_counts.k1.D_1111.open}, and lies above 0 on {n interval_counts.k1.D_1111.above}
  ({x above_k1_1111}).
* The naive interval would give {n interval_counts.k1.D_1111.naive_below},
  {n interval_counts.k1.D_1111.naive_open} and {n interval_counts.k1.D_1111.naive_above}. It claims
  too much.
* For D 2111 the corrected counts are {n interval_counts.k1.D_2111.below},
  {n interval_counts.k1.D_2111.open} and {n interval_counts.k1.D_2111.above}. The interval lies
  above
  0 on {x above_k1_2111}.
* Over the 16 datasets, the median ratio of D 1111 is {r across.k1.D_1111.median_ratio} with the
  interval {ci across.k1.D_1111}. For D 2111 it is {r across.k1.D_2111.median_ratio},
  {ci across.k1.D_2111}. For DiscENN it is {r across.k1.DiscENN.median_ratio},
  {ci across.k1.DiscENN}.
* These intervals are wide. Sixteen datasets do not fix the median ratio well.

### 3.2 Results per dataset

* {t s_datasets_k1} to {t s_datasets_k9} give MAE, RMSE, the ratio, the share kept and the random
  subsets. There is one table per k.
* A random subset is "as good" when its MAE is at most the MAE of the sample.
* With one neighbour, at least 93 of 100 random subsets are as good as D 1111 on
  {x random_bad_1111}.
  On these four datasets the median over the seeds is 100 of 100.
* At most 10 of 100 are as good on {x random_good_1111}.

### 3.3 Class labels

* Our preparation never computes a class. It only recodes it.
* The source computes one class in part from the target: the risk symbol of Automobile starts from
  the price of the car.
* In seven more datasets the class may be recorded after the target and because of it. The flagged
  datasets are {l class.flagged}.
* No sign of this was found for {l class.not_flagged}.
* Where the source is silent, the table says "our reading" or "not documented".
* The class helps T only where its removal raises the error. With one neighbour the corrected
  interval shows this on {l class.k1.removal_raises_mae_of_T}. This dataset is not flagged. No
  flagged dataset shows it for k = 1, 3 or 5. For k = 9 it also shows on German, which is flagged.
* With one neighbour, no Holm-adjusted conclusion changes when the class is removed from the 4
  datasets named in advance, or from all 8 flagged ones. The Friedman test stays significant for
  every k.
* With more neighbours, some p-values near 0.05 cross the line. Without the class in the 8 flagged
  datasets these are: {x changes_8}.
* Without the class in the 4 named datasets they are: {x changes_4}.
* Without the class in all 16 datasets, D 1111 is significantly worse than DiscENN with one
  neighbour (Holm p {p no_class.all_16.k1.p_holm.D_1111__vs__DiscENN}).

### 3.4 Cost

* Step 0 scales the data and computes all distances. Every method needs it.
* On Credit, one fold of D 1111 takes {f3 cost.Credit.D_1111.step0.wall_s} s for Step 0,
  {f3 cost.Credit.D_1111.selection.wall_s} s for the selection and
  {f4 cost.Credit.D_1111.prediction_k1.wall_s} s for the prediction with one neighbour. The total is
  {f3 cost.Credit.D_1111.total_k1.wall_s} s. T needs {f3 cost.Credit.T.total_k1.wall_s} s, DiscENN
  {f3 cost.Credit.DiscENN.total_k1.wall_s} s and DROP3-RT
  {f3 cost.Credit.DROP3-RT.total_k1.wall_s} s. Each value is a median over the folds, so the parts
  do
  not add up exactly.
* Step 0 takes {s cost.summary.Credit.step0_share_of_total} of this total. So a fast selection saves
  little of the whole cost when the distances are computed once.
* The prediction from D 1111 takes {s cost.summary.Credit.prediction_over_T} of the time of T on
  Credit, {s cost.summary.Contraceptive.prediction_over_T} on Contraceptive and
  {s cost.summary.Hall-of-Fame.prediction_over_T} on Hall-of-Fame.
* The selection of ε-CIS is faster than all eight baselines on {x fastest_selection}.
* Memory grows as m². The slope of log memory against log m is {f2 scaling.Step_0.fit.memory_slope}
  for Step 0 and {f2 scaling.ε-CIS.selection.memory_slope} for the selection of ε-CIS.
* Time: the slope is {f2 scaling.Step_0.fit.time_slope} for Step 0,
  {f2 scaling.ε-CIS.selection.time_slope} for the selection of ε-CIS and
  {f2 scaling.ε-CIS.fit.time_slope} for both together.
* With all {n design.largest} objects of Credit, Step 0 peaks at
  {f0 scaling.Step_0.fit.peak_mb_4037} MB
  and the selection of ε-CIS at {f0 scaling.ε-CIS.selection.peak_mb_4037} MB. The selections of
  RegENN, RegCNN and DiscENN need below 1 MB, those of the DROP methods about
  {f0 scaling.DROP2-RE.selection.peak_mb_4037} MB, and that of CRDISA
  {f0 scaling.CRDISA.selection.peak_mb_4037} MB, beside the distances.

### 3.5 Tests

* Friedman with one neighbour: χ² = {f2 friedman.k1.chi2} with the tie correction and
  {f2 friedman.k1.chi2_uncorrected} without it. From the ranks printed with two decimals it is
  {f2 friedman.k1.chi2_printed_ranks}. The value in the paper is the one with the tie correction.
* The value 54.39 of Reviewer 3 does not come out of any of these.
* Ties with one neighbour: {x ties_k1}.
* The tie-corrected χ² for k = 3, 5 and 9 is {f2 friedman.k3.chi2}, {f2 friedman.k5.chi2} and
  {f2 friedman.k9.chi2}. Every p is below 0.001, also for the Iman–Davenport F
  (F = {f2 friedman.k1.F} with one neighbour).
* All Wilcoxon tests are {n pair.sided} and exact. There are {n pair.k1.family} tests per k.
* D 1111 against DROP2-RT: D is lower on {n pair.k1.D_1111__vs__DROP2-RT.lower} of 16 datasets,
  W = {n pair.k1.D_1111__vs__DROP2-RT.W}, p = {f4 pair.k1.D_1111__vs__DROP2-RT.p} before and
  {p pair.k1.D_1111__vs__DROP2-RT.p_holm} after Holm's correction.
* D 1111 against DROP3-RT: lower on {n pair.k1.D_1111__vs__DROP3-RT.lower},
  W = {n pair.k1.D_1111__vs__DROP3-RT.W}, p = {f4 pair.k1.D_1111__vs__DROP3-RT.p} and
  {p pair.k1.D_1111__vs__DROP3-RT.p_holm}.
* With one neighbour, only one of the {n pair.k1.family} tests is significant: D 2111 is worse than
  DiscENN (Holm p {p pair.k1.D_2111__vs__DiscENN.p_holm}).
* Empty samples: R 1211 is empty on Glass in all 100 folds, for each p. CRDISA is empty on Penguins
  in {n fallback.main.Penguins.CRDISA.folds} folds. R is not in the tests.
* The ratio of CRDISA on Penguins is {r fallback.crdisa.as_now.k1.ratio_penguins} now,
  {r fallback.crdisa.left_out.k1.ratio_penguins} without these folds and
  {r fallback.crdisa.mean_target.k1.ratio_penguins} when the mean target predicts. The present rule
  favours CRDISA a little.
* No mean rank, no χ² and no Holm p changes, for any k. So no conclusion changes.

### 3.6 Ties at the k-th neighbour

* The prediction averages the targets of all training objects at a distance of at most d_k, the k-th
  smallest distance.
* If several objects tie at d_k, all of them count, so the average can use more than k objects.
* With one neighbour this happens on Cats for {s ties.Cats.T.k1.share} of the predictions from T, on
  Irish for {s ties.Irish.T.k1.share} and on Contraceptive for {s ties.Contraceptive.T.k1.share}.
* On the other 13 datasets it happens for at most {s1 derived.ties_k1_elsewhere} of them.

### 3.7 Theory

* The candidate is always in L. This was checked in all 16 variants on
  {thousands theory.samples} random samples and the 16 datasets: {n theory.violations} violations.
* With the open sphere (C1) an idle object is never in L, because no distance is below 0.
* With the closed sphere (C2) an idle object is in L when it lies at distance 0 from the candidate
  and its counter is above 1. Then it can lose its counter and be removed.
* The example x = (3, 3, 0), y = (5, 2, 8), p = 2 shows it. C1 gives {x example_C1}. C2 gives
  {x example_C2}. Object 2 is idle.
* On the 16 datasets with p = 10, no idle object is removed under C2.
* The counter never falls below 1 ({n theory.1111.lowest_counter} is the lowest value seen). The
  counter counts the object itself, so 1 means that only the object itself is left.

### 3.8 Failure mode and quota

* In one sentence: on these datasets ε-CIS thins a part of the target range, the removed
  objects then
  lie far from every kept object, and the error rises there; a random subset keeps every part in
  proportion.
* Hall-of-Fame: D 1111 keeps {x deciles_hall} of target deciles 7, 8, 9 and 10. Its error in
  decile 9
  is {f2 failure.Hall-of-Fame.1111.highest_mae_ratio} times that of T.
* Automobile: it keeps {x deciles_auto} of deciles 8, 9 and 10. The error is up to
  {f2 failure.Automobile.1111.highest_mae_ratio} times that of T.
* Penguins: it keeps {x deciles_penguins} of deciles 7 and 8. The error is up to
  {f2 failure.Penguins.1111.highest_mae_ratio} times that of T.
* Auto-MPG is milder. Every decile keeps at least {s failure.Auto-MPG.1111.lowest_share}, but the
  error in deciles 6 to 8 is up to {f2 failure.Auto-MPG.1111.highest_mae_ratio} times that of T.
* A removed object lies {x gaps_weak} times as far from its nearest kept object as objects usually
  lie from their nearest neighbour. On Credit it is {f1 thinned.Credit.1111.gap} times, on
  Arrhythmia {f1 thinned.Arrhythmia.1111.gap} times.
* On Credit every decile keeps at least {s failure.Credit.1111.lowest_share}, on Arrhythmia at least
  {s failure.Arrhythmia.1111.lowest_share}.
* No single sign is enough. Contraceptive has a large gap
  ({f1 thinned.Contraceptive.1111.gap} times) and a ratio of only
  {r quota.Contraceptive.1111.plain.k1.ratio}.
* The quota returns removed objects to a decile until D keeps the share q of it. It is an
  experiment.
  It is not a variant of ε-CIS.
* The quota does not repair the four datasets. At q = 0.20 still 100 of 100 random subsets are as
  good as D 1111 on each of them.
* It does reduce the loss on Hall-of-Fame (ratio {r quota.Hall-of-Fame.1111.plain.k1.ratio} →
  {r quota.Hall-of-Fame.1111.q20.k1.ratio}), Automobile ({r quota.Automobile.1111.plain.k1.ratio} →
  {r quota.Automobile.1111.q20.k1.ratio}) and Penguins ({r quota.Penguins.1111.plain.k1.ratio} →
  {r quota.Penguins.1111.q20.k1.ratio}). It does nothing for Auto-MPG
  ({r quota.Auto-MPG.1111.plain.k1.ratio} → {r quota.Auto-MPG.1111.q20.k1.ratio}).
* The price is small for D 1111. The median share kept stays at
  {s quota.k1.1111.q20.median_share}. Hall-of-Fame grows most, from
  {s quota.Hall-of-Fame.1111.plain.share} to {s quota.Hall-of-Fame.1111.q20.share}.
* For D 2111 the median share grows from {s quota.k1.2111.plain.median_share} to
  {s quota.k1.2111.q20.median_share}.
* It hurts a little elsewhere. The largest harm is on Irish with D 2111 at q = 0.20: the ratio goes
  from {r quota.Irish.2111.plain.k1.ratio} to {r quota.Irish.2111.q20.k1.ratio}, and
  {f1 quota.Irish.2111.q20.random_median} instead of {f1 quota.Irish.2111.plain.random_median}
  random
  subsets are as good.
* With one neighbour no change is significant over the 16 datasets (smallest Holm p
  {p derived.quota_k1_smallest_p}).
"""

SUMMARY = """\
**Better.** With one neighbour, D 1111 has a lower MAE than T on {n table2.D_1111.below_1} of 16
datasets. The corrected interval confirms this on {n interval_counts.k1.D_1111.below} of them
({x below_k1_1111}). At most 10 of 100 random subsets are as good as D 1111 on {x random_good_1111}.
For k = 3, 5 and 9 it is significantly better than CRDISA. Its selection is faster than that of all
eight baselines on {x fastest_selection}.

**No significant difference.** With one neighbour, no test shows a significant difference between
D 1111 and any baseline or T. The smallest Holm-adjusted p is {p derived.k1_1111_smallest_p}
({x k1_1111_closest}). This does not show that the errors are the same: the interval of the median
ratio is {ci across.k1.D_1111}.

**Worse.** D 1111 is never significantly better than RegENN, RegCNN, DiscENN or a DROP method,
for any
k. For k = 5 it is significantly worse than {x worse_k5_1111}. For k = 9 it is significantly
worse than
{x worse_k9_1111}. D 2111 is significantly worse than DiscENN with one neighbour. DiscENN has the
lowest median ratio with one neighbour ({r across.k1.DiscENN.median_ratio}) and keeps less
({s table2.DiscENN.median_share} against {s table2.D_1111.median_share}). On {x random_bad_1111} at
least 93 of 100 random subsets are as good as D 1111.

**In short.** ε-CIS is a procedure with a proven structure and a fast selection. Its accuracy is
competitive with one neighbour. It is not a more accurate method, and the paper should not suggest
that it is.
"""

WORDING = """\
* Write "no significant difference was found". Do not write that two methods are equal, the same or
  just as good.
* Always give the interval next to such a statement. It shows how large the difference may still be.
* A Holm-adjusted p of 1.000 says only that the data do not separate the two methods.
* Example: "With one neighbour no significant difference between D of 1111 and any baseline was
  found
  (two-sided Wilcoxon signed-rank tests, Holm-adjusted, smallest p =
  {p derived.k1_1111_smallest_p});
  with 16 datasets this does not show that the errors are the same."
* For one dataset: "the 95 % interval of the difference contains 0", not "there is no difference".
"""

PROBLEMS = """\
1. **Some folds were computed again without asking first.** The rule was to say so before any new
   computation. Round 1 had no errors per fold and no selections, so the replay was started at once.
   It changed nothing: all {thousands replay.values_compared} values that round 1 had saved came out
   equal. No file of round 1 was written.
2. **The memory of each selection alone was measured as well.** Round 1 had only the peak of a whole
   fit. That peak is the peak of Step 0 for every method, so it says nothing about the selections.
3. **The class of Automobile is not free of the target.** The documentation of round 1 said that no
   class is derived from the target. This was too strong, and it is corrected. The sentence "no sign
   of target leakage" in Sect. 4.3 must change too.
4. **Two kinds of ratio.** Table 2 uses the ratio of the pooled errors, mean over the seeds. The
   intervals per dataset use the mean of the 100 fold ratios. The two differ a little. On Auto-MPG
   they are {r dataset.k1.Auto-MPG.D_1111.ratio} and {r folds.k1.Auto-MPG.D_1111.ratio.mean}.
   {x whisker_check}
5. **Two kinds of decile shares.** The manuscript gives the shares for ε-CIS on the whole
   dataset. The
   new tables give them for the training parts, where the errors are measured. So 0–15 % becomes
   {x range_hall} on Hall-of-Fame, and 6–19 % becomes {x range_auto} on Automobile. Both are
   correct.
6. **The CPU clock is coarse.** It moves in steps of about 16 ms. Short operations show 0. Use the
   wall-clock times.
7. **The LaTeX files were not compiled.** No LaTeX is installed here. The table widths were computed
   from the metrics of the font. Table 2 is {f1 table2.width_cm} cm wide and the cost table
   {f1 table_cost.width_cm} cm.
8. **The Wilcoxon interval covers {s1 pair.ci_coverage}.** The exact test with 16 datasets has no
   95.0 % interval. This is the closest one above.
9. **Some sources are silent about their class.** For these datasets the provenance is our reading,
   and {t s_classes} says so.
"""
"""A numbered list."""

COVERAGE = """\
@ R1.1–R1.6
status: no action needed
evidence: `round1.differences` is empty
quote: The results of the first revision are unchanged.

@ R1.7 code and data
status: open until the release
evidence: the Zenodo records of releases 1.1.0 and 1.2.0
quote: The code, the data and all results are public and archived with a DOI.
facts: Zenodo makes the new DOI when release 1.2.0 is public. It is checked then.

@ R1.a framing
status: manuscript only
evidence: Section 4 of this report; `tables/table2.*`; {t s_pairs}
quote: ε-CIS is a procedure with a proven structure and a fast selection; its accuracy is \
competitive, not superior.
facts: With one neighbour no significant difference to any baseline (smallest Holm p \
{p derived.k1_1111_smallest_p}); for k = 5 worse than {x worse_k5_1111}.

@ R1.b failure mode
status: done
evidence: {t s_thinned} to {t s_quota_summary}; `failure.*`, `quota.*`
quote: On four datasets ε-CIS thins a part of the target range, and at least 93 of 100 random \
subsets of the same size are as good; a quota of 20 % per target decile reduces the loss on \
three of \
them but does not remove it.

@ R1.c memory
status: done
evidence: {t s_scaling}, {t s_cost_peak}; `scaling.*.memory_slope`
quote: The distance matrix and the holding digraph take O(m²) memory; the measured slopes are \
{f2 scaling.Step_0.fit.memory_slope} and {f2 scaling.ε-CIS.selection.memory_slope}.

@ R1.d Table 2: CD and marks
status: done
evidence: `tables/table2.*`; `friedman.k1.cd`
quote: The caption gives the Nemenyi critical difference ({f2 friedman.k1.cd}), and * marks \
p-values \
that are significant at 0.05.

@ R1.e Figure 1
status: done
evidence: `figures/figure1.*`, `figures/figure1_ci.*`
quote: All text in Figure 1 is at least 8 pt at the printed width of 7.5 cm.

@ R1.f Eq. (3)
status: manuscript only
evidence: none needed
quote: Eq. (3) is now a displayed equation.
facts: Layout only. No number is involved.

@ R1.g counter stops at 1
status: done
evidence: {t s_conditions}; `theory.*.lowest_counter`
quote: The counter counts the object itself, so g_j = 1 means that no other object is left in its \
count, and L requires g_j > 1.

@ R2.8–R2.13
status: no action needed
evidence: `round1.differences` is empty
quote: The results of the first revision are unchanged.

@ R2.new p₁ = p₂ = 1.000
status: done
evidence: {t s_pairs}; `pair.k1.D_1111__vs__DROP2-RT.*`
quote: The tests are two-sided: against DROP2-RT, D of 1111 is lower on \
{n pair.k1.D_1111__vs__DROP2-RT.lower} of 16 datasets with p = \
{f4 pair.k1.D_1111__vs__DROP2-RT.p}, which Holm's correction for {n pair.k1.family} tests \
raises to \
{p pair.k1.D_1111__vs__DROP2-RT.p_holm}.

@ R2.14 one-sided or two-sided
status: done
evidence: `tables/table2.*` (caption); `pair.sided`
quote: All Wilcoxon signed-rank tests are two-sided.

@ R2.refs references
status: manuscript only
evidence: none needed
quote: The reference list stays in IEEE order and has no self-citation.
facts: Cite the software DOI in the text, not in the reference list.

@ R3.15, R3.16, R3.21, R3.22, R3.23
status: no action needed
evidence: `round1.differences` is empty
quote: The results of the first revision are unchanged.

@ R3.17 no 95 % intervals
status: done
evidence: {t s_intervals_k1} to {t s_across}; `folds.*`, `across.*`
quote: The median ratio of D of 1111 is {r across.k1.D_1111.median_ratio} with a 95 % bootstrap \
interval of {ci across.k1.D_1111}.

@ R3.18 no absolute errors
status: done
evidence: {t s_datasets_k1} to {t s_datasets_k9}; `dataset.*`
quote: The supplement gives the absolute MAE and RMSE of every method on every dataset.

@ R3.19 leakage not excluded
status: done
evidence: {t s_classes} to {t s_class_tests}; `class.*`, `no_class.*`
quote: In eight datasets the class may depend on the target; without the class in these \
datasets no \
conclusion for one neighbour changes.
facts: Leakage is not excluded for Automobile, whose class starts from the price.

@ R3.20 no prediction times
status: done
evidence: {t s_cost_wall}; `tables/table_cost.*`; `cost.*.prediction_k1.wall_s`
quote: On Credit, predicting one fold takes {ms cost.Credit.D_1111.prediction_k1.wall_s} ms \
from D of \
1111 and {ms cost.Credit.T.prediction_k1.wall_s} ms from T.

@ R3.new-a Friedman χ²
status: done
evidence: {t s_friedman}, {t s_ranks}; `friedman.k1.*`
quote: χ² = {f2 friedman.k1.chi2} uses the unrounded mean ranks and the tie correction; without \
the \
correction it is {f2 friedman.k1.chi2_uncorrected}.

@ R3.new-b idle objects under C2
status: done
evidence: {t s_conditions}, {t s_idle}; `theory.example`, `idle.*`
quote: Under C2 an idle object at distance 0 from the candidate belongs to L while its counter is \
above 1, and it can be removed; under C1 it never belongs to L.

@ R3.new-c empty samples
status: done
evidence: {t s_fallbacks} to {t s_fallback_tests}; `fallback.*`, `empty_sample.*`
quote: Only {n fallback.main.Penguins.CRDISA.folds} folds of CRDISA on Penguins are affected, \
and no \
rank, χ² or adjusted p changes when they are left out or predicted by the mean target.

@ R3.24 intervals for dependent repetitions
status: done
evidence: {t s_intervals_k1} to {t s_interval_counts}; `folds.*`, `interval_counts.*`
quote: The corrected resampled t interval of the MAE difference to T contains 0 on \
{n interval_counts.k1.D_1111.open} of 16 datasets for D of 1111 and one neighbour.

@ R3.25 supplement per dataset
status: done
evidence: {t s_datasets_k1} to {t s_datasets_k9}; `SUPPLEMENT.md`
quote: The supplement gives MAE, RMSE, the share kept and the random subsets for every dataset.

@ R3.26 provenance of the classes
status: done
evidence: {t s_classes}; `DATASETS.md`; `class.flagged`
quote: The class is never computed by us; the source derives it in part from the target only for \
Automobile, and seven more classes may have been recorded because of the target.
facts: "Explicitly excluding" target-derived information is not possible for Automobile. The \
comparison without the class answers the point instead.

@ R3.27 prediction time and total cost
status: done
evidence: {t s_cost_wall} to {t s_cost_peak}; `tables/table_cost.*`; `cost.*`
quote: On Credit one fold takes {f3 cost.Credit.D_1111.total_k1.wall_s} s in total with D of \
1111, of \
which the distances take {s cost.summary.Credit.step0_share_of_total}.

@ R3.28 Friedman and empty samples
status: done
evidence: {t s_friedman}; {t s_fallback_ratio} to {t s_fallback_tests}
quote: Both checks confirm the reported test: χ² = {f2 friedman.k1.chi2}, and the empty samples \
change \
no conclusion.

@ R3.29 ties at the boundary
status: done
evidence: {t s_ties}; `ties.*`
quote: The prediction averages every training object at a distance of at most d_k, so all \
objects tied \
at the boundary count.

@ R3.30 non-significance
status: done
evidence: {t s_pairs}; Section 7 of this report; `pair.*.ci_low`
quote: No significant difference was found, which does not show that the errors are the same.

@ R3.31 references
status: manuscript only
evidence: none needed
quote: The reference list stays in IEEE order and has no self-citation.
facts: Nothing to change.

@ R3.title
status: done
evidence: `README.md`, `CITATION.cff`, `SUPPLEMENT.md`
quote: The title is now "Compactness-Based Instance Selection for Nearest-Neighbour Regression: \
Graph-Theoretic Analysis and Benchmark Evaluation".
facts: The software keeps its name, ε-Compactness Instance Selection (ε-CIS).

"""

GUIDE = """\
@ Title
old: Compactness-Radius Training Set Reduction for Nearest-Neighbour Regression on \
Heterogeneous Data
new: Compactness-Based Instance Selection for Nearest-Neighbour Regression: Graph-Theoretic \
Analysis \
and Benchmark Evaluation
names: —

@ Abstract
old: the basic variant differs significantly from none of them, and its selection is the \
fastest on \
the five largest datasets
new: With one neighbour no significant difference to any of them was found (two-sided tests, \
Holm's correction). With five and nine neighbours RegENN, DROP2-RE and DROP3-RE are significantly \
better. On four datasets random subsets of the same size are as good. The selection is the \
fastest on the five largest datasets. These values stay: {s table2.D_1111.median_share} and \
{r table2.D_1111.median_ratio} for 1111, {s table2.D_2111.median_share} and \
{r table2.D_2111.median_ratio} for 2111, {s table2.DiscENN.median_share} and \
{r table2.DiscENN.median_ratio} for DiscENN.
names: `table2.*`, `pair.k5.*`, `pair.k9.*`, `dataset.k1.*.random_median`

@ Sect. 1, last paragraph
old: We contribute the procedure with four design choices as switches, a structural theory …
new: Say that the contribution is the procedure, its structural theory and an efficient \
selection. Say \
that the accuracy is competitive and not superior.
names: `table2.*`

@ Algorithm 1, line 6
old: gj←gj−1, and move Sj to R if gj=1
new: Keep the line. Add: "The counter counts S_j itself, so 1 means that nothing else is left, \
and L \
requires g_j > 1."
names: `theory.1111.lowest_counter`

@ Sect. 2.4, class column
old: the class column is kept as a nominal feature
new: Add: "The class is never computed by us. In eight datasets it may depend on the target \
({x flagged_list}); for Automobile it starts in part from the price. The supplement gives the \
provenance and the comparison without the class."
names: `class.flagged`, {t s_classes}

@ Sect. 2.4, ties
old: averaging the targets tied at the k-th distance
new: "The prediction averages the targets of all training objects at a distance of at most d_k, \
the \
k-th smallest distance. If several objects tie at d_k, all of them count."
names: `ties.*`, {t s_ties}

@ Sect. 2.4, empty samples
old: An empty training sample is replaced by TV (only R of 1211 on Glass and 14 folds of CRDISA on \
Penguins)
new: Add: "Leaving these folds out, or predicting the mean target, changes no rank, no χ² and no \
adjusted p."
names: `fallback.main.Penguins.CRDISA.folds`, `empty_sample.*`

@ Sect. 2.4, tests
old: the Friedman test with the Nemenyi critical difference and Wilcoxon signed-rank tests … with \
Holm's correction
new: "the Friedman test (χ² from unrounded mean ranks, corrected for ties) with the Nemenyi \
critical \
difference, and two-sided Wilcoxon signed-rank tests with Holm's correction over the \
{n pair.k1.family} tests of one k"
names: `friedman.k1.chi2`, `pair.sided`, `pair.k1.family`

@ Sect. 2.4, intervals
old: (nothing)
new: "Per dataset we give 95 % corrected resampled t intervals over the 100 folds, which allow for \
the dependence of the repetitions; for the median ratio over the datasets we give a 95 % bootstrap \
interval." The method is by Nadeau and Bengio (2003).
names: `folds.*`, `across.*`

@ Data statement
old: archived at doi:10.5281/zenodo.25158047 (v1.1.0)
new: The DOI of release 1.2.0, after the release.
names: —

@ Sect. 3, first paragraph
old: hence every waiting object has gj≥2, and the candidate belongs to L
new: Add: "An idle object has r = 0. Under C1 it never belongs to L. Under C2 it belongs to L \
if it lies \
at distance 0 from the candidate and g > 1, and it can then be removed."
names: `theory.violations`, `theory.idle_in_l_under_C1`, {t s_conditions}

@ Sect. 3.1
old: the radii, the counters, G and the peeling take O(m²) time … measured time grows as m^1.95
new: Add: "The distance matrix and G take O(m²) memory. The measured peak grows as \
m^{f2 scaling.Step_0.fit.memory_slope} for the distances and as \
m^{f2 scaling.ε-CIS.selection.memory_slope} for the selection." The m^1.95 is for both steps \
together; \
the selection alone grows as m^{f2 scaling.ε-CIS.selection.time_slope}.
names: `scaling.Step_0.fit.memory_slope`, `scaling.ε-CIS.selection.memory_slope`, \
`scaling.ε-CIS.selection.time_slope`

@ Sect. 3.3
old: under C2 the sample x=3,3,0, y=5,2,8 removes the idle S2
new: Keep it. Add: "On the sixteen datasets with p = 10 no idle object is removed under C2."
names: `theory.example`, `idle.total.1121.removed`

@ Table 2, caption
old: … Friedman mean rank, and Holm-adjusted Wilcoxon p against D of 1111 (p1) and 2111 (p2)
new: Take the caption of `tables/table2.md`. It adds the 95 % interval, the Nemenyi critical \
difference ({f2 friedman.k1.cd}), "two-sided" and the meaning of *.
names: `friedman.k1.cd`

@ Table 2, columns
old: Ratio, < 1, IQR, Kept, Rank, p1, p2
new: One more column, the 95 % interval. All other values stay. The table is \
{f1 table2.width_cm} cm wide.
names: `table2.*`

@ Figure 1
old: the figure of round 1
new: Take `figures/figure1` (or `figures/figure1_ci` with the intervals of D of 1111). The \
points are \
the same. Choose one version.
names: `dataset.k1.*.D_1111.ratio`

@ Sect. 4.3, Friedman
old: χ2=54.82, p<0.001
new: Keep it. Add "(corrected for ties; {f2 friedman.k1.chi2_uncorrected} without the correction)".
names: `friedman.k1.chi2`, `friedman.k1.chi2_uncorrected`

@ Sect. 4.3, main result
old: after Holm's correction D of 1111 differs significantly from no method
new: "no significant difference between D of 1111 and any method was found". Add the interval \
{ci across.k1.D_1111} of the median ratio.
names: `across.k1.D_1111.*`, `pair.k1.*`

@ Sect. 4.3, random subsets
old: 0–15% of target deciles 7–10 on Hall-of-Fame and 6–19% of deciles 8–10 on Automobile
new: {x range_hall} and {x range_auto}, over the training parts of the folds. The old values \
are for the \
whole datasets. The factor \
{f2 failure.Hall-of-Fame.1111.highest_mae_ratio} stays.
names: `failure.Hall-of-Fame.1111.share_by_decile`, `failure.Automobile.1111.share_by_decile`, \
`failure.Hall-of-Fame.1111.highest_mae_ratio`

@ Sect. 4.3, class label
old: Without the class label, the MAE of T changes by a median factor of 0.997 and the ratio of D \
becomes 1.030: no sign of target leakage
new: Keep {r class.k1.median_t_without_over_with} and \
{r class.k1.D_1111.median_ratio_without}. Replace the last words: "In eight datasets the class may \
depend on the target. Without it in these datasets no conclusion for one neighbour changes. For \
k = 3, 5 and 9 some p-values near 0.05 cross the level; for k = 5 the differences to DROP2-RE and \
DROP3-RE are then no longer significant."
names: `no_class.8_flagged.changed_tests`, {t s_class_tests}

@ Sect. 4.3, cost
old: one fold of ε-CIS takes 0.049, 0.384 and 0.042 s … the shared distances take 1.745 s on Credit
new: Keep the values. Add `tables/table_cost` with prediction and total: \
{f3 cost.Contraceptive.D_1111.total_k1.wall_s}, {f3 cost.Credit.D_1111.total_k1.wall_s} and \
{f3 cost.Hall-of-Fame.D_1111.total_k1.wall_s} s for ε-CIS, against \
{f3 cost.Contraceptive.T.total_k1.wall_s}, {f3 cost.Credit.T.total_k1.wall_s} and \
{f3 cost.Hall-of-Fame.T.total_k1.wall_s} s for T.
names: `cost.*.total_k1.wall_s`

@ Sect. 5, limitations
old: one distance, untuned baselines and repetitions of cross-validation that share data
new: Add: "On four datasets ({x random_bad_1111}) the selection thins a part of the target \
range, and \
random subsets of the same size are as good. A minimum quota of 20 % per target decile lowers \
the ratio \
on Hall-of-Fame from {r quota.Hall-of-Fame.1111.plain.k1.ratio} to \
{r quota.Hall-of-Fame.1111.q20.k1.ratio}, but it does not remove the failure." Add the O(m²) memory.
names: `failure.*`, `quota.*`

@ Sect. 6
old: differs significantly from none of eight established methods with one neighbour
new: "shows no significant difference to any of eight established methods with one neighbour, \
and is \
significantly worse than three of them with five neighbours"
names: `pair.k1.*`, `pair.k5.*`

@ Supplement
old: (nothing)
new: Submit `SUPPLEMENT.md` or `SUPPLEMENT.tex` as the supplementary file. It has \
{n derived.tables} \
numbered tables. Refer to them as Table S1, S2, …
names: `supplement.tables`

"""

FILES = """\
* Files of `exports/revision/` and `exports/article/` checked against their SHA-256 from before this
  round: {n round1.unchanged.files}.
* Changed: {x manifest_changed}. Missing: {x manifest_missing}.
* The list is `round1_files.sha256`. A test checks it.
* Every number that both rounds have was compared. Differences: {x round1_differences}.
"""

__all__ = [
    "COMMANDS",
    "COVERAGE",
    "FILES",
    "GUIDE",
    "INTRODUCTION",
    "PARTS",
    "PROBLEMS",
    "RESULTS",
    "SUMMARY",
    "WORDING",
]
