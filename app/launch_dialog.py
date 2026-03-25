"""
launch_dialog.py  —  Startup dialog: pick video source + tracker type.
"""
from pathlib import Path

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QLineEdit, QPushButton, QComboBox,
    QGroupBox, QCheckBox, QSpinBox, QDialogButtonBox,
    QFileDialog, QSizePolicy,
)

_DEFAULT_VIDEO = "/Users/gaurav/classic_tracker/video_test/nadir_crosswalk_ped.mp4"

# Human-readable display names for tracker keys
_TRACKER_LABELS = {
    "csrt":      "CSRT  (OpenCV)",
    "kcf":       "KCF  (OpenCV)",
    "bytetrack": "ByteTrack  (YOLO)",
    "siamrpn":   "SiamRPN  (PySOT)",
    "ostrack":   "OSTrack  (third-party)",
}

_DARK = """
QDialog, QWidget {
    background: #1e1e1e; color: #d4d4d4; font-size: 12px;
}
QGroupBox {
    border: 1px solid #3c3c3c; border-radius: 4px;
    margin-top: 6px; padding-top: 6px;
    font-weight: bold; color: #569cd6;
}
QLineEdit, QSpinBox, QComboBox {
    background: #2d2d2d; border: 1px solid #3c3c3c;
    border-radius: 3px; padding: 3px 6px; color: #d4d4d4;
}
QPushButton {
    background: #2d2d2d; border: 1px solid #3c3c3c;
    border-radius: 4px; padding: 5px 12px; color: #d4d4d4;
}
QPushButton:hover  { background: #3c3c3c; border-color: #569cd6; }
QPushButton:pressed{ background: #264f78; }
QPushButton#launchBtn {
    background: #264f78; border-color: #569cd6;
    font-weight: bold; padding: 7px 20px;
}
QPushButton#launchBtn:hover { background: #1e3a5f; }
QCheckBox::indicator {
    width: 13px; height: 13px;
    border: 1px solid #3c3c3c; border-radius: 2px; background: #2d2d2d;
}
QCheckBox::indicator:checked { background: #569cd6; border-color: #569cd6; }
QLabel#unavailLabel { color: #888; font-style: italic; }
"""


class LaunchDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Tracker Lab — Select Video & Tracker")
        self.setStyleSheet(_DARK)
        self.setMinimumWidth(560)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        self._build_ui()
        self._populate_trackers()

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setSpacing(14)
        root.setContentsMargins(16, 16, 16, 16)

        # ── Video source ──────────────────────────────────────────────────────
        vid_group = QGroupBox("Video Source")
        vid_layout = QVBoxLayout(vid_group)
        vid_layout.setSpacing(8)

        # File path row
        file_row = QHBoxLayout()
        self._file_edit = QLineEdit(_DEFAULT_VIDEO)
        self._file_edit.setPlaceholderText("Path to video file…")
        self._file_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        browse_btn = QPushButton("Browse…")
        browse_btn.setFixedWidth(80)
        browse_btn.clicked.connect(self._browse_file)
        file_row.addWidget(self._file_edit)
        file_row.addWidget(browse_btn)
        vid_layout.addLayout(file_row)

        # Webcam toggle
        cam_row = QHBoxLayout()
        self._webcam_chk = QCheckBox("Use webcam instead")
        self._webcam_chk.toggled.connect(self._on_webcam_toggled)
        cam_row.addWidget(self._webcam_chk)
        cam_row.addSpacing(16)
        cam_row.addWidget(QLabel("Index:"))
        self._cam_spin = QSpinBox()
        self._cam_spin.setRange(0, 10)
        self._cam_spin.setFixedWidth(55)
        self._cam_spin.setEnabled(False)
        cam_row.addWidget(self._cam_spin)
        cam_row.addStretch()
        vid_layout.addLayout(cam_row)

        root.addWidget(vid_group)

        # ── Tracker selection ─────────────────────────────────────────────────
        trk_group = QGroupBox("Tracker")
        trk_layout = QVBoxLayout(trk_group)
        trk_layout.setSpacing(8)

        combo_row = QHBoxLayout()
        combo_row.addWidget(QLabel("Tracker:"))
        self._tracker_combo = QComboBox()
        self._tracker_combo.setMinimumWidth(240)
        self._tracker_combo.currentIndexChanged.connect(self._on_tracker_changed)
        combo_row.addWidget(self._tracker_combo)
        combo_row.addStretch()
        trk_layout.addLayout(combo_row)

        self._tracker_note = QLabel("")
        self._tracker_note.setObjectName("unavailLabel")
        self._tracker_note.setWordWrap(True)
        trk_layout.addWidget(self._tracker_note)

        root.addWidget(trk_group)

        # ── Buttons ───────────────────────────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        self._launch_btn = QPushButton("Launch")
        self._launch_btn.setObjectName("launchBtn")
        self._launch_btn.setDefault(True)
        self._launch_btn.clicked.connect(self.accept)
        btn_row.addWidget(self._launch_btn)
        root.addLayout(btn_row)

    def _populate_trackers(self):
        try:
            from trackers import list_trackers
            available, unavailable = list_trackers()
        except Exception:
            available, unavailable = ["csrt"], {}

        for name in available:
            label = _TRACKER_LABELS.get(name, name.upper())
            self._tracker_combo.addItem(label, userData=name)

        for name, reason in unavailable.items():
            label = _TRACKER_LABELS.get(name, name.upper()) + "  [unavailable]"
            idx = self._tracker_combo.count()
            self._tracker_combo.addItem(label, userData=name)
            # Grey out unavailable entries via the model
            model = self._tracker_combo.model()
            item  = model.item(idx)
            if item:
                from PyQt5.QtGui import QColor
                item.setForeground(QColor("#666666"))
                item.setEnabled(False)

        if self._tracker_combo.count() > 0:
            self._tracker_combo.setCurrentIndex(0)

    # ── slots ─────────────────────────────────────────────────────────────────

    def _browse_file(self):
        start = str(Path(self._file_edit.text()).parent) if self._file_edit.text() else str(Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Video File", start,
            "Video Files (*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v *.ts *.mts);;All Files (*)"
        )
        if path:
            self._file_edit.setText(path)

    def _on_webcam_toggled(self, on: bool):
        self._file_edit.setEnabled(not on)
        self._cam_spin.setEnabled(on)

    def _on_tracker_changed(self, _idx: int):
        name = self._tracker_combo.currentData()
        notes = {
            "csrt":      "Full CSRT deep-dive: live param sliders, Kalman, jump detector.",
            "kcf":       "KCF tracker — fast, no deep-dive params panel.",
            "bytetrack": "YOLO + ByteTrack — requires ultralytics & lapx.",
            "siamrpn":   "SiamRPN — requires PySOT installation.",
            "ostrack":   "OSTrack — requires third_party/OSTrack setup.",
        }
        self._tracker_note.setText(notes.get(name or "", ""))

    # ── result accessors ──────────────────────────────────────────────────────

    @property
    def source(self):
        """Returns an int (camera index) or str (file path)."""
        if self._webcam_chk.isChecked():
            return self._cam_spin.value()
        return self._file_edit.text().strip()

    @property
    def tracker_name(self) -> str:
        return self._tracker_combo.currentData() or "csrt"
