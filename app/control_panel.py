"""
control_panel.py  —  Right-side scrollable control panel.

Sections
--------
  Presets        – load predefined JSONs, save current as new
  Stats          – live fps / track_ms / frame / confidence readout
  Annotations    – per-annotation checkboxes
  CSRT Params    – bool feature toggles + continuous param sliders
  Jump Detector  – dist / size / iou threshold sliders
  Kalman         – enable checkbox + noise sliders
  Graphs         – embedded pyqtgraph plots

Signals
-------
  params_changed(dict)       – full params dict, emitted on any change
  annotations_changed(dict)  – full annotations dict, emitted on any toggle
  preset_load_requested(str) – path of JSON the user selected
"""
import json
import os
from pathlib import Path

from PyQt5.QtCore    import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QComboBox, QScrollArea, QInputDialog, QFileDialog,
    QMessageBox, QSizePolicy,
)

from app.param_defs  import (
    CSRT_FLOAT_PARAMS, CSRT_BOOL_PARAMS,
    JUMP_PARAMS, KALMAN_PARAMS, ANNOTATION_DEFS,
    default_params,
)
from app.widgets     import ParamSlider, BoolParam, CollapsibleSection
from app.graph_panel import GraphPanel

_PRESETS_DIR = Path(__file__).parent / "presets"


# ─────────────────────────────────────────────────────────────────────────────
# StatsBar
# ─────────────────────────────────────────────────────────────────────────────

class StatsBar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(10)

        self._fps   = QLabel("FPS --.-")
        self._ms    = QLabel("-- ms")
        self._frame = QLabel("Fr --")
        self._conf  = QLabel("Conf --")
        self._jumps = QLabel("Jumps --")

        for lbl in (self._fps, self._ms, self._frame, self._conf, self._jumps):
            lbl.setObjectName("statLabel")
            layout.addWidget(lbl)
        layout.addStretch()

    def update(self, stats: dict, result: dict):
        self._fps.setText(f"FPS {stats.get('fps', 0):.1f}")
        self._ms.setText(f"{stats.get('track_ms', 0):.1f} ms")
        total = stats.get('total_frames', 0)
        fn    = stats.get('frame_no', 0)
        self._frame.setText(f"Fr {fn}" + (f"/{total}" if total else ""))
        self._conf.setText(f"Conf {result.get('conf', 0):.2f}")
        self._jumps.setText(f"Jumps {result.get('total_jumps', 0)}")


# ─────────────────────────────────────────────────────────────────────────────
# ControlPanel
# ─────────────────────────────────────────────────────────────────────────────

class ControlPanel(QWidget):
    params_changed      = pyqtSignal(dict)
    annotations_changed = pyqtSignal(dict)

    def __init__(self, initial_params: dict | None = None, parent=None):
        super().__init__(parent)
        self.setFixedWidth(340)

        self._params      = dict(initial_params) if initial_params else default_params()
        self._annotations = {k: d for k, _, d in ANNOTATION_DEFS}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Stats bar (always visible, no scroll)
        self._stats_bar = StatsBar()
        outer.addWidget(self._stats_bar)

        # Scrollable area for controls
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(scroll, stretch=1)

        container = QWidget()
        scroll.setWidget(container)
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(4, 4, 4, 4)
        vlay.setSpacing(0)

        # ── sections ──────────────────────────────────────────────────────────
        vlay.addWidget(self._build_presets())
        vlay.addWidget(self._build_annotations())
        vlay.addWidget(self._build_csrt_bools())
        vlay.addWidget(self._build_csrt_floats())
        vlay.addWidget(self._build_jump())
        vlay.addWidget(self._build_kalman())

        # Graphs
        graphs_sec = CollapsibleSection("Live Graphs", expanded=True)
        self._graphs = GraphPanel()
        graphs_sec.add_widget(self._graphs)
        vlay.addWidget(graphs_sec)
        vlay.addStretch()

    # ── section builders ──────────────────────────────────────────────────────

    def _build_presets(self) -> CollapsibleSection:
        sec = CollapsibleSection("Presets", expanded=True)
        row = QHBoxLayout()

        self._preset_combo = QComboBox()
        self._preset_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._refresh_presets()
        row.addWidget(self._preset_combo)

        load_btn = QPushButton("Load")
        load_btn.setFixedWidth(48)
        load_btn.clicked.connect(self._load_preset)
        row.addWidget(load_btn)

        save_btn = QPushButton("Save as…")
        save_btn.clicked.connect(self._save_preset)
        row.addWidget(save_btn)

        sec.add_layout(row)
        return sec

    def _build_annotations(self) -> CollapsibleSection:
        sec = CollapsibleSection("Annotations", expanded=True)
        self._ann_widgets: dict[str, BoolParam] = {}
        for key, label, default in ANNOTATION_DEFS:
            w = BoolParam(key, label, default)
            w.toggled.connect(self._on_annotation_toggled)
            self._ann_widgets[key] = w
            sec.add_widget(w)
        return sec

    def _build_csrt_bools(self) -> CollapsibleSection:
        sec = CollapsibleSection("CSRT Features", expanded=False)
        self._bool_widgets: dict[str, BoolParam] = {}
        for key, label, default in CSRT_BOOL_PARAMS:
            w = BoolParam(key, label, self._params.get(key, default))
            w.toggled.connect(self._on_param_bool_changed)
            self._bool_widgets[key] = w
            sec.add_widget(w)
        return sec

    def _build_csrt_floats(self) -> CollapsibleSection:
        sec = CollapsibleSection("CSRT Parameters", expanded=True)
        self._float_widgets: dict[str, ParamSlider] = {}
        for pdef in CSRT_FLOAT_PARAMS:
            w = ParamSlider(pdef)
            w.set_value(self._params.get(pdef.key, pdef.default))
            w.value_changed.connect(self._on_param_float_changed)
            self._float_widgets[pdef.key] = w
            sec.add_widget(w)
        return sec

    def _build_jump(self) -> CollapsibleSection:
        sec = CollapsibleSection("Jump Detector", expanded=True)
        self._jump_widgets: dict[str, ParamSlider] = {}
        for pdef in JUMP_PARAMS:
            w = ParamSlider(pdef)
            w.set_value(self._params.get(pdef.key, pdef.default))
            w.value_changed.connect(self._on_param_float_changed)
            self._jump_widgets[pdef.key] = w
            sec.add_widget(w)
        return sec

    def _build_kalman(self) -> CollapsibleSection:
        sec = CollapsibleSection("Kalman Predictor", expanded=False)
        self._kalman_enabled = BoolParam("kalman_enabled", "Enable Kalman", False)
        self._kalman_enabled.toggled.connect(self._on_param_bool_changed)
        sec.add_widget(self._kalman_enabled)

        self._kalman_widgets: dict[str, ParamSlider] = {}
        for pdef in KALMAN_PARAMS:
            w = ParamSlider(pdef)
            w.set_value(self._params.get(pdef.key, pdef.default))
            w.value_changed.connect(self._on_param_float_changed)
            self._kalman_widgets[pdef.key] = w
            sec.add_widget(w)
        return sec

    # ── slots ─────────────────────────────────────────────────────────────────

    def _on_param_float_changed(self, key: str, value: float):
        self._params[key] = value
        # keep graph threshold lines in sync
        if key in ("dist_thresh", "iou_thresh"):
            self._graphs.set_thresholds(
                self._params.get("dist_thresh", 0.35),
                self._params.get("iou_thresh",  0.35),
            )
        self.params_changed.emit(dict(self._params))

    def _on_param_bool_changed(self, key: str, value: bool):
        self._params[key] = value
        self.params_changed.emit(dict(self._params))

    def _on_annotation_toggled(self, key: str, value: bool):
        self._annotations[key] = value
        self.annotations_changed.emit(dict(self._annotations))

    # ── preset handling ───────────────────────────────────────────────────────

    def _refresh_presets(self):
        self._preset_combo.clear()
        if _PRESETS_DIR.is_dir():
            for f in sorted(_PRESETS_DIR.glob("*.json")):
                self._preset_combo.addItem(f.stem, userData=str(f))

    def _load_preset(self):
        path = self._preset_combo.currentData()
        if not path or not os.path.exists(path):
            return
        try:
            with open(path) as f:
                data = json.load(f)
            merged = {**data.get("csrt", {}),
                      **data.get("jump_detector", {}),
                      **data.get("kalman", {})}
            self.apply_params(merged)
            self.params_changed.emit(dict(self._params))
        except Exception as e:
            QMessageBox.warning(self, "Load failed", str(e))

    def _save_preset(self):
        name, ok = QInputDialog.getText(self, "Save Preset", "Preset name:")
        if not ok or not name.strip():
            return
        name = name.strip()
        path = _PRESETS_DIR / f"{name}.json"
        _PRESETS_DIR.mkdir(exist_ok=True)

        csrt_keys  = {p.key for p in CSRT_FLOAT_PARAMS} | {k for k,_,_ in CSRT_BOOL_PARAMS}
        jump_keys  = {p.key for p in JUMP_PARAMS}
        kalman_keys= {p.key for p in KALMAN_PARAMS} | {"kalman_enabled"}

        data = {
            "meta": {"name": name, "description": ""},
            "csrt":          {k: v for k,v in self._params.items() if k in csrt_keys},
            "jump_detector": {k: v for k,v in self._params.items() if k in jump_keys},
            "kalman":        {k: v for k,v in self._params.items() if k in kalman_keys},
        }
        try:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self._refresh_presets()
            # select the new preset
            idx = self._preset_combo.findText(name)
            if idx >= 0:
                self._preset_combo.setCurrentIndex(idx)
        except Exception as e:
            QMessageBox.warning(self, "Save failed", str(e))

    # ── public API ────────────────────────────────────────────────────────────

    def apply_params(self, params: dict):
        """Bulk-set all sliders/checkboxes from a params dict (no signal storm)."""
        self._params.update(params)
        for key, w in self._float_widgets.items():
            if key in params: w.set_value(params[key])
        for key, w in self._bool_widgets.items():
            if key in params: w.set_value(params[key])
        for key, w in self._jump_widgets.items():
            if key in params: w.set_value(params[key])
        for key, w in self._kalman_widgets.items():
            if key in params: w.set_value(params[key])
        if "kalman_enabled" in params:
            self._kalman_enabled.set_value(params["kalman_enabled"])

    def get_params(self) -> dict:
        return dict(self._params)

    def get_annotations(self) -> dict:
        return dict(self._annotations)

    def apply_annotations(self, ann_dict: dict):
        """Bulk-set annotation checkboxes without emitting a signal storm."""
        for key, val in ann_dict.items():
            if key in self._ann_widgets:
                self._ann_widgets[key].set_value(bool(val))
        self._annotations.update({k: bool(v) for k, v in ann_dict.items()
                                   if k in self._ann_widgets})

    def update_stats(self, stats: dict, result: dict):
        self._stats_bar.update(stats, result)
        self._graphs.update_data(result)
