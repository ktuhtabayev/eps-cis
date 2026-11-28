"""Parameter forms built from a plug-in's parameter type.

A normalizer or metric with parameters declares a frozen pydantic dataclass
(:mod:`eps_cis.core.registry`); the form shows one editor per field — a check box for a flag, a
spin box for a number (with the bounds of the field's constraints), a line for a list of numbers
— so a plug-in added later gets its form without any GUI code.
"""

from __future__ import annotations

import typing
from collections.abc import Iterable
from typing import Any

import annotated_types
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from eps_cis.core.registry import Registry

LIMIT = 1e9
"""The bound of a number field without a constraint."""
INT_LIMIT = 2**31 - 1
"""The largest value of a Qt spin box."""


def bounds(metadata: Iterable[Any]) -> tuple[float, float]:
    """The lower and upper bound the constraints of a field give (± :data:`LIMIT` by default)."""
    low, high = -LIMIT, LIMIT
    for item in metadata:
        if isinstance(item, annotated_types.Ge):
            low = float(item.ge)  # type: ignore[arg-type]
        elif isinstance(item, annotated_types.Gt):
            low = float(item.gt)  # type: ignore[arg-type]
        if isinstance(item, annotated_types.Le):
            high = float(item.le)  # type: ignore[arg-type]
        elif isinstance(item, annotated_types.Lt):
            high = float(item.lt)  # type: ignore[arg-type]
    return low, high


def parse_numbers(text: str) -> tuple[float, ...]:
    """``1, 2.5; 3`` → ``(1.0, 2.5, 3.0)``; an empty text gives ``()``.

    Raises:
        ValueError: A part is not a number.
    """
    return tuple(float(part) for part in text.replace(";", ",").split(",") if part.strip())


class ParamsForm(QWidget):
    """The editors of one plug-in's parameters (empty when it takes none)."""

    changed = Signal()
    """A value was edited."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """An empty form; :meth:`set_plugin` fills it."""
        super().__init__(parent)
        self._layout = QFormLayout(self)
        self._layout.setContentsMargins(16, 0, 0, 0)
        self.editors: dict[str, QWidget] = {}
        """Field name → its editor."""
        self._defaults: dict[str, Any] = {}

    def clear(self) -> None:
        """Show no parameters (``auto`` and plug-ins without parameters)."""
        while self._layout.rowCount():
            self._layout.removeRow(0)
        self.editors.clear()
        self._defaults.clear()

    def set_plugin(self, registry: Registry[Any], name: str, values: dict[str, Any]) -> None:
        """Show the parameters of plug-in ``name`` with ``values`` (the defaults elsewhere)."""
        self.clear()
        params_type = registry.info(name).params_type
        if params_type is None:
            return
        fields: dict[str, Any] = getattr(params_type, "__pydantic_fields__", {})
        for field_name, info in fields.items():
            self._defaults[field_name] = info.default
            editor = self._editor(
                info.annotation, info.metadata, values.get(field_name, info.default)
            )
            self.editors[field_name] = editor
            label = QLabel(field_name.replace("_", " "))
            if info.description:
                label.setToolTip(info.description)
            self._layout.addRow(label, editor)

    def _editor(self, annotation: Any, metadata: list[Any], value: Any) -> QWidget:
        if annotation is bool:
            box = QCheckBox()
            box.setChecked(bool(value))
            box.toggled.connect(self.changed)
            return box
        low, high = bounds(metadata)
        if annotation is int:
            spin = QSpinBox()
            spin.setRange(int(max(low, -INT_LIMIT)), int(min(high, INT_LIMIT)))
            spin.setValue(int(value))
            spin.valueChanged.connect(self.changed)
            return spin
        if annotation is float:
            number = QDoubleSpinBox()
            number.setDecimals(6)
            number.setRange(low, high)
            number.setValue(float(value))
            number.valueChanged.connect(self.changed)
            return number
        line = QLineEdit()
        if typing.get_origin(annotation) is tuple:
            line.setPlaceholderText("numbers separated by commas (empty: the default)")
            line.setText(", ".join(f"{v:g}" for v in value))
        else:
            line.setText("" if value is None else str(value))
        line.editingFinished.connect(self.changed)
        return line

    def values(self) -> dict[str, Any]:
        """The parameters that differ from their defaults, JSON-compatible.

        Raises:
            ValueError: A list of numbers holds something else.
        """
        found: dict[str, Any] = {}
        for name, editor in self.editors.items():
            default = self._defaults[name]
            value: Any
            if isinstance(editor, QCheckBox):
                value = editor.isChecked()
            elif isinstance(editor, QSpinBox | QDoubleSpinBox):
                value = editor.value()
            else:
                text = editor.text().strip() if isinstance(editor, QLineEdit) else ""
                value = parse_numbers(text) if isinstance(default, tuple) else text
            if value != default:
                found[name] = list(value) if isinstance(value, tuple) else value
        return found
