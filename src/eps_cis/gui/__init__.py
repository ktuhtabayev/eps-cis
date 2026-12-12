r"""The desktop application of ε-CIS (PySide6, ADR-025).

Workflow: Dataset → Configure → Run → Results → Readings → Training samples → Export. The
application is one more interface above the services — it computes nothing itself. A run is
:func:`~eps_cis.services.experiment.run_experiment` in a worker thread; what the pages show are
the tables (:mod:`eps_cis.export.tables`) and figures (:mod:`eps_cis.export.figures`) the
exporters write, so the screen, the exported files and the six-object example cannot disagree.

PySide6 is the optional extra ``[gui]``; nothing here is imported by the library or the command
line unless the application is started (``eps-cis gui`` or ``eps-cis-gui``).
"""

from __future__ import annotations

GUI_EXTRA_HINT = 'the desktop application needs PySide6: pip install "eps-cis[gui]"'
"""Shown when the application is started without PySide6."""

DOCUMENTATION_FOLDER = "documentation"
"""The folder beside the executable that holds the documentation site built for reading
offline (``scripts/build_exe.py``); Help → Documentation opens its ``index.html``."""

__all__ = ["DOCUMENTATION_FOLDER", "GUI_EXTRA_HINT"]
