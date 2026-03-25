"""
widgets.py  —  Reusable PyQt5 widgets for the control panel.

  ParamSlider       – linked QSlider + QDoubleSpinBox for a single numeric param
  BoolParam         – labelled QCheckBox for boolean params
  CollapsibleSection – QGroupBox with a toggle button to show/hide its content
"""
from PyQt5.QtCore    import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QSlider, QDoubleSpinBox, QCheckBox,
    QGroupBox, QToolButton, QSizePolicy, QFrame,
)

from app.param_defs import ParamDef


# ─────────────────────────────────────────────────────────────────────────────
# ParamSlider
# ─────────────────────────────────────────────────────────────────────────────

class ParamSlider(QWidget):
    """
    Horizontal slider + spinbox linked together.

      ┌─────────────────────────────────────────┐
      │  filter_lr          ─────●─────  0.020  │
      └─────────────────────────────────────────┘

    Signals
    -------
    value_changed(key: str, value: float)
    """
    value_changed = pyqtSignal(str, float)

    _SLIDER_STEPS = 1000   # internal integer resolution of the slider

    def __init__(self, pdef: ParamDef, parent=None):
        super().__init__(parent)
        self._def     = pdef
        self._blocked = False   # prevent feedback loops

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(6)

        # Label
        lbl = QLabel(pdef.label)
        lbl.setFixedWidth(118)
        lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        lbl.setToolTip(f"key: {pdef.key}  range: [{pdef.min_val}, {pdef.max_val}]")
        layout.addWidget(lbl)

        # Slider
        self._slider = QSlider(Qt.Horizontal)
        self._slider.setRange(0, self._SLIDER_STEPS)
        self._slider.setValue(self._to_slider(pdef.default))
        self._slider.setFixedHeight(18)
        layout.addWidget(self._slider, stretch=1)

        # Spinbox
        self._spin = QDoubleSpinBox()
        self._spin.setDecimals(pdef.decimals)
        self._spin.setRange(pdef.min_val, pdef.max_val)
        self._spin.setSingleStep(pdef.step)
        self._spin.setValue(pdef.default)
        self._spin.setFixedWidth(68)
        self._spin.setAlignment(Qt.AlignRight)
        layout.addWidget(self._spin)

        # Link
        self._slider.valueChanged.connect(self._slider_moved)
        self._spin.valueChanged.connect(self._spin_moved)

    # ── value conversion ──────────────────────────────────────────────────────

    def _to_slider(self, v: float) -> int:
        d = self._def
        frac = (v - d.min_val) / max(1e-12, d.max_val - d.min_val)
        return int(round(frac * self._SLIDER_STEPS))

    def _from_slider(self, s: int) -> float:
        d = self._def
        frac = s / self._SLIDER_STEPS
        raw  = d.min_val + frac * (d.max_val - d.min_val)
        # snap to step grid
        if d.step > 0:
            raw = round(raw / d.step) * d.step
        return float(np.clip(raw, d.min_val, d.max_val)) if _NP else max(d.min_val, min(d.max_val, raw))

    # ── slots ─────────────────────────────────────────────────────────────────

    def _slider_moved(self, pos: int):
        if self._blocked: return
        val = self._from_slider(pos)
        self._blocked = True
        self._spin.setValue(val)
        self._blocked = False
        self.value_changed.emit(self._def.key, val)

    def _spin_moved(self, val: float):
        if self._blocked: return
        self._blocked = True
        self._slider.setValue(self._to_slider(val))
        self._blocked = False
        self.value_changed.emit(self._def.key, val)

    # ── public API ────────────────────────────────────────────────────────────

    def set_value(self, v: float):
        self._blocked = True
        self._spin.setValue(v)
        self._slider.setValue(self._to_slider(v))
        self._blocked = False

    def get_value(self) -> float:
        return self._spin.value()


# small helper used inside _from_slider
try:
    import numpy as np
    _NP = True
except ImportError:
    _NP = False


# ─────────────────────────────────────────────────────────────────────────────
# BoolParam
# ─────────────────────────────────────────────────────────────────────────────

class BoolParam(QWidget):
    """Labelled checkbox for a boolean tracker param."""
    toggled = pyqtSignal(str, bool)   # (key, value)

    def __init__(self, key: str, label: str, default: bool, parent=None):
        super().__init__(parent)
        self._key = key
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        self._cb = QCheckBox(label)
        self._cb.setChecked(default)
        self._cb.toggled.connect(lambda v: self.toggled.emit(self._key, v))
        layout.addWidget(self._cb)
        layout.addStretch()

    def set_value(self, v: bool):
        self._cb.setChecked(v)

    def get_value(self) -> bool:
        return self._cb.isChecked()


# ─────────────────────────────────────────────────────────────────────────────
# CollapsibleSection
# ─────────────────────────────────────────────────────────────────────────────

class CollapsibleSection(QWidget):
    """
    A titled section that can be collapsed/expanded with a toggle button.

      ▼  CSRT Parameters
      ┌──────────────────┐
      │  filter_lr  ...  │
      │  padding    ...  │
      └──────────────────┘
    """

    def __init__(self, title: str, expanded: bool = True, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 4)
        outer.setSpacing(0)

        # Header row
        header = QWidget()
        header.setObjectName("sectionHeader")
        hlay = QHBoxLayout(header)
        hlay.setContentsMargins(4, 3, 4, 3)

        self._toggle = QToolButton()
        self._toggle.setCheckable(True)
        self._toggle.setChecked(expanded)
        self._toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self._toggle.setFixedSize(18, 18)
        self._toggle.toggled.connect(self._on_toggle)
        hlay.addWidget(self._toggle)

        title_lbl = QLabel(f"<b>{title}</b>")
        title_lbl.mousePressEvent = lambda e: self._toggle.click()
        hlay.addWidget(title_lbl)
        hlay.addStretch()
        outer.addWidget(header)

        # Content area
        self._content = QWidget()
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 4, 4, 4)
        self._content_layout.setSpacing(2)
        self._content.setVisible(expanded)
        outer.addWidget(self._content)

        # Separator
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setObjectName("separator")
        outer.addWidget(line)

    def _on_toggle(self, checked: bool):
        self._toggle.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)
        self._content.setVisible(checked)

    def add_widget(self, w: QWidget):
        self._content_layout.addWidget(w)

    def add_layout(self, layout):
        self._content_layout.addLayout(layout)
