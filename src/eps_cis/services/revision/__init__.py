"""The revision's experiments: one command, ``eps-cis revision``, writes ``exports/revision/``.

Modules:

:mod:`.provenance`
    what every output records: the command, the git commit, the source fingerprint, the versions,
    the settings and the seeds;
:mod:`.grid`
    the cross-validated grid — every dataset × seed × fold, the ε-CIS variants × divisors p, the
    eight baselines, the whole training part T and k-NN with k ∈ {1, 3, 5, 9} — and its stages
    (the main grid and the ablations);
:mod:`.runner`
    the resumable cache (one entry per dataset, seed and stage) and the parallel execution;
:mod:`.analyses`
    analyses on whole datasets: the decomposition of R, the small-spread table, the Gower check,
    the visiting order, the target deciles;
:mod:`.stats`
    the statistics over seeds and datasets (Friedman, Nemenyi, Wilcoxon–Holm; needs scipy, the
    extra ``analysis``);
:mod:`.timing`
    run time, memory and scalability (sequential, single-threaded);
:mod:`.outputs`
    the tables, figures, ``numbers.json`` and the report.
"""
