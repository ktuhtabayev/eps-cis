r"""ε-Compactness Instance Selection (ε-CIS).

Implements «Алгоритм селекции обучающей выборки для задачи регрессии»: every object Sᵢ of a
sample E₀ with a quantitative target y gets the number g(Sᵢ) of objects ε-close to it in the
target (|yᵢ − yⱼ| < ε, Sᵢ included) and the radius r(Sᵢ) — the distance to the farthest of them,
its radius of compactness by the target. The objects are visited by descending priority 1/r(Sᵢ);
the set L of the objects whose sphere holds the visited object decides whether it moves to R or is
blocked and its neighbours' counters are lowered. The result is R, the selected (removed) objects,
and D = E₀ \ R, the reduced sample.

Layers: :mod:`.core` (pure numerical core: normalizers, metrics, Steps 0–7, readings, cases,
hyperspheres, the 2-D map, k-NN regression), :mod:`.config`, :mod:`.data`, :mod:`.services`,
:mod:`.export`, :mod:`.cli` and :mod:`.gui` (the desktop application, optional extra ``[gui]``).
"""

import logging
from importlib.metadata import PackageNotFoundError, version

TITLE = "ε-Compactness Instance Selection (ε-CIS)"
"""The full title of the algorithm."""
DISPLAY_NAME = "ε-CIS"
"""The short name shown in interfaces."""
PROBLEM_TITLE = "Алгоритм селекции обучающей выборки для задачи регрессии"
"""The title of the problem statement."""

try:
    __version__ = version("eps-cis")
except PackageNotFoundError:  # pragma: no cover - source tree without installation
    __version__ = "0+unknown"

# A library never configures logging on import; applications call log.configure_logging().
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = ["DISPLAY_NAME", "PROBLEM_TITLE", "TITLE", "__version__"]
