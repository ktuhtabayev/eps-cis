"""Background work: a run, an analysis, an evaluation or an export in a worker thread.

The interface never blocks — the sweep over p or the evaluation of a large dataset takes seconds to
minutes. A :class:`Task` runs one plain function of the services in a
:class:`~PySide6.QtCore.QThread` and reports its result or its error back to the GUI thread
through signals.
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from typing import Any

from PySide6.QtCore import QObject, QThread, Signal, Slot

from eps_cis.errors import EpsCISError

logger = logging.getLogger(__name__)


class Task(QThread):
    """Runs ``function()`` in a worker thread."""

    succeeded = Signal(object)
    """The function's return value."""
    failed = Signal(str)
    """A one-line message (a deliberate error) or a traceback (a bug)."""

    def __init__(self, function: Callable[[], Any], parent: QObject | None = None) -> None:
        """Prepare the task; :meth:`start` runs it."""
        super().__init__(parent)
        self._function = function

    def run(self) -> None:
        """Run the function (in the worker thread)."""
        try:
            result = self._function()
        except EpsCISError as error:
            self.failed.emit(str(error))
        except Exception:  # a bug: show the traceback instead of losing it in the thread
            logger.exception("background task failed")
            self.failed.emit(traceback.format_exc())
        else:
            self.succeeded.emit(result)


class TaskRunner(QObject):
    """Keeps the running tasks alive and lets a page wait for them (tests, closing).

    The tasks report to the runner's own slots, which call the callbacks: when the runner is
    deleted with its page, Qt drops what its tasks still had queued for it.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        """No task yet."""
        super().__init__(parent)
        self._pending: dict[Task, tuple[Callable[[Any], None], Callable[[str], None]]] = {}
        """Tasks whose result has not been delivered yet, with their callbacks."""
        self._threads: set[Task] = set()
        """Tasks whose thread has not been cleaned up yet."""

    def start(
        self,
        function: Callable[[], Any],
        on_success: Callable[[Any], None],
        on_failure: Callable[[str], None],
    ) -> Task:
        """Run ``function`` in a new task and report to the callbacks (in the GUI thread)."""
        task = Task(function, self)
        self._pending[task] = (on_success, on_failure)
        self._threads.add(task)
        task.succeeded.connect(self._succeeded)
        task.failed.connect(self._failed)
        task.finished.connect(self._finished)
        task.start()
        return task

    def _delivered(self) -> tuple[Callable[[Any], None], Callable[[str], None]] | None:
        """The callbacks of the task that sent the result (it is no longer pending)."""
        sender = self.sender()
        return self._pending.pop(sender, None) if isinstance(sender, Task) else None

    @Slot(object)
    def _succeeded(self, value: object) -> None:
        callbacks = self._delivered()
        if callbacks is not None:
            callbacks[0](value)

    @Slot(str)
    def _failed(self, message: str) -> None:
        callbacks = self._delivered()
        if callbacks is not None:
            callbacks[1](message)

    @Slot()
    def _finished(self) -> None:
        sender = self.sender()
        if isinstance(sender, Task) and sender in self._threads:
            self._threads.discard(sender)
            self._pending.pop(sender, None)
            sender.wait()  # ``finished`` comes just before the thread ends: never delete it running
            sender.deleteLater()

    def busy(self) -> bool:
        """Whether a task has not delivered its result yet."""
        return bool(self._pending)

    def wait(self, milliseconds: int = 300_000) -> bool:
        """Wait for every running task; returns whether all ended in time."""
        return all(task.wait(milliseconds) for task in list(self._threads))
