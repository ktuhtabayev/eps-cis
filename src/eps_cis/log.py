"""Structured logging for the applications.

A record carries its context as key–value pairs through ``extra``::

    logger.info("Step 1 computed", extra={"m": 6, "epsilon": 925.0})

On the console this reads ``10:41:07 INFO    eps_cis.core: Step 1 computed m=6 epsilon=925.0``;
a run folder receives the same records as JSON lines.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO

PACKAGE_LOGGER = "eps_cis"
CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"

_BUILTIN_FIELDS = frozenset(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {
    "message",
    "asctime",
    "taskName",
}
_MARK = "_eps_cis_handler"


def record_fields(record: logging.LogRecord) -> dict[str, object]:
    """The key–value context a record received through ``extra``."""
    return {
        key: value
        for key, value in vars(record).items()
        if key not in _BUILTIN_FIELDS and not key.startswith("_")
    }


def _shown(value: object) -> str:
    return repr(value) if isinstance(value, str) else str(value)


class KeyValueFormatter(logging.Formatter):
    """A readable line followed by the record's ``key=value`` context."""

    def format(self, record: logging.LogRecord) -> str:
        """Format the record and append its context."""
        line = super().format(record)
        fields = record_fields(record)
        if fields:
            line += " " + " ".join(f"{key}={_shown(value)}" for key, value in fields.items())
        return line


class JsonFormatter(logging.Formatter):
    """One JSON object per record: UTC time, level, logger, message and the context."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialise the record as one JSON line."""
        payload: dict[str, object] = {
            "time": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            **record_fields(record),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(
    level: int | str = logging.INFO,
    *,
    stream: TextIO | None = None,
    json_path: Path | None = None,
) -> logging.Logger:
    """Configure the package logger for an application (CLI, GUI, scripts).

    A second call replaces the handlers the first one added, so it is safe once per run.

    Args:
        level: Minimum level of the package logger.
        stream: Console stream; ``sys.stderr`` by default.
        json_path: Optional file that receives every record as a JSON line.

    Returns:
        The package logger.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)
    for handler in list(logger.handlers):
        if getattr(handler, _MARK, False):
            logger.removeHandler(handler)
            handler.close()

    console = logging.StreamHandler(stream if stream is not None else sys.stderr)
    console.setFormatter(KeyValueFormatter(CONSOLE_FORMAT, datefmt="%H:%M:%S"))
    handlers: list[logging.Handler] = [console]
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        to_file = logging.FileHandler(json_path, encoding="utf-8")
        to_file.setFormatter(JsonFormatter())
        handlers.append(to_file)

    for handler in handlers:
        setattr(handler, _MARK, True)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger
