"""The pure numerical core of ε-CIS: no I/O, no GUI, deterministic.

Every public function names the step of the definition it implements:

* Step 0 — :mod:`.normalizers` (scale unification), :mod:`.metrics` (ρ) and :mod:`.distances`
  (from the feature values to the distance matrix, also for objects outside E₀);
* ε and Step 1 — :mod:`.characteristics` (g, r and the priority 1/r) on :mod:`.neighbours`;
* Steps 2–7 — :mod:`.algorithm` (queue, L, Step 5a, Step 5b, R and D) with the readings of the
  open points in :mod:`.readings`;
* :mod:`.cases` — the 18 cases of the checklist of the six-object example; :mod:`.hyperspheres`
  — Steps 1–5 as spheres; :mod:`.mapping` — the 2-D map; :mod:`.regression` — k-NN regression.

:mod:`.registry` provides the plug-in mechanism.
"""
