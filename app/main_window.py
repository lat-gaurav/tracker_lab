"""
main_window.py  —  MainWindow and VideoWidget.

VideoWidget handles:
  • Displaying frames (QLabel + QPixmap)
  • Rubber-band ROI selection (click-drag to draw a new bbox)

MainWindow wires together:
  • VideoThread ↔ VideoWidget ↔ ControlPanel
  • Control bar (pause, step, reselect, save frame)
  • Status bar
"""
import cv2
import numpy as np
from pathlib import Path

from PyQt5.QtCore    import Qt, QRect, QPoint, pyqtSlot, pyqtSignal, QTimer
from PyQt5.QtGui     import QPixmap, QImage, QPainter, QPen, QFont, QColor
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QPushButton, QLabel, QStatusBar,
    QSlider, QSizePolicy, QFileDialog, QSpinBox, QDoubleSpinBox, QComboBox,
    QTabWidget, QTextEdit, QScrollArea, QLineEdit,
    QApplication, QAbstractSpinBox,
)

from app.video_thread   import VideoThread
from app.control_panel  import ControlPanel
from app.drawing        import apply_annotations_multi, draw_detections
from app.param_defs     import default_params, ANNOTATION_DEFS

_CONFIG_PATH   = Path(__file__).parent.parent / "config" / "default.json"
_SESSION_PATH  = Path(__file__).parent.parent / "config" / "session.json"

def _iou_xywh(a, b) -> float:
    """IoU between two (x, y, w, h) bounding boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(ax, bx);  iy = max(ay, by)
    iw = min(ax+aw, bx+bw) - ix
    ih = min(ay+ah, by+bh) - iy
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float(aw*ah + bw*bh - inter)


_DARK_STYLE = """
QMainWindow, QWidget {
    background-color: #1e1e1e;
    color: #d4d4d4;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #3c3c3c;
    border-radius: 4px;
    margin-top: 6px;
    padding-top: 6px;
    font-weight: bold;
    color: #569cd6;
}
#sectionHeader {
    background: #252526;
    border-radius: 3px;
}
#separator {
    color: #3c3c3c;
    max-height: 1px;
}
QScrollArea { border: none; }
QSlider::groove:horizontal {
    height: 4px; background: #3c3c3c; border-radius: 2px;
}
QSlider::handle:horizontal {
    background: #569cd6; width: 12px; height: 12px;
    margin: -4px 0; border-radius: 6px;
}
QSlider::sub-page:horizontal {
    background: #264f78; border-radius: 2px;
}
QDoubleSpinBox, QSpinBox {
    background: #2d2d2d; border: 1px solid #3c3c3c;
    border-radius: 3px; padding: 1px 3px; color: #d4d4d4;
}
QPushButton {
    background: #2d2d2d; border: 1px solid #3c3c3c;
    border-radius: 4px; padding: 4px 10px; color: #d4d4d4;
}
QPushButton:hover  { background: #3c3c3c; border-color: #569cd6; }
QPushButton:pressed{ background: #264f78; }
QPushButton#dangerBtn { border-color: #d16969; }
QPushButton#dangerBtn:hover { background: #3c2020; }
QCheckBox::indicator {
    width: 13px; height: 13px;
    border: 1px solid #3c3c3c; border-radius: 2px; background: #2d2d2d;
}
QCheckBox::indicator:checked { background: #569cd6; border-color: #569cd6; }
QComboBox {
    background: #2d2d2d; border: 1px solid #3c3c3c;
    border-radius: 3px; padding: 3px 8px; color: #d4d4d4;
}
QComboBox QAbstractItemView { background: #2d2d2d; selection-background-color: #264f78; }
#statLabel { color: #888888; font-size: 11px; }
QStatusBar { background: #252526; color: #888888; font-size: 11px; }
QToolButton { background: transparent; border: none; }
QTabWidget::pane { border: 1px solid #3c3c3c; }
QTabBar::tab {
    background: #252526; color: #888; padding: 4px 8px;
    border: 1px solid #3c3c3c; border-bottom: none;
    min-width: 44px;
}
QTabBar::tab:selected { background: #1e1e1e; color: #d4d4d4; }
QTabBar::tab:hover:!selected { color: #c0c0c0; background: #2d2d2d; }
QTabBar::tab:disabled { color: #444; }
QTextEdit {
    background: #1a1a1a; border: 1px solid #3c3c3c;
    color: #9cdcfe; font-family: Consolas, monospace; font-size: 11px;
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# VideoWidget
# ─────────────────────────────────────────────────────────────────────────────

class VideoWidget(QLabel):
    """
    Displays video frames.

    Two selection modes (chosen by caller):
      drag=False  (video running)  — single click places a fixed-size bbox
                                     centred on the click; live preview follows cursor.
      drag=True   (video paused)   — click-drag draws a freeform bbox.

    Emits roi_selected(tuple) with (x,y,w,h) in frame coordinates.
    """
    roi_selected = pyqtSignal(tuple)   # (x, y, w, h) in frame coords

    DEFAULT_ROI_W = 120
    DEFAULT_ROI_H = 80

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background: #111111;")

        self._selecting  = False
        self._drag_mode  = False     # True = paused drag, False = click
        self._dragging   = False     # True while mouse button is held in drag mode
        self._drag_origin = QPoint()
        self._mouse_pos  = QPoint()
        self._frame_size = (1, 1)
        self._roi_fw     = self.DEFAULT_ROI_W
        self._roi_fh     = self.DEFAULT_ROI_H
        self._snap_radius: int | None = None  # frame-pixel snap radius; None = hidden

    def set_snap_radius(self, r: int | None):
        """Set the snap-radius circle drawn around the cursor (frame pixels, or None)."""
        self._snap_radius = r
        if self._selecting and not self._drag_mode:
            self.update()

    def set_roi_size(self, fw: int, fh: int):
        self._roi_fw = max(4, fw)
        self._roi_fh = max(4, fh)
        if self._selecting and not self._drag_mode:
            self.update()

    def start_roi_selection(self, drag: bool = False):
        self._selecting   = True
        self._drag_mode   = drag
        self._dragging    = False
        self._mouse_pos   = QPoint()
        self._drag_origin = QPoint()
        self.setCursor(Qt.CrossCursor)
        self.setMouseTracking(True)
        self.update()

    # ── painting ──────────────────────────────────────────────────────────────

    def paintEvent(self, e):
        super().paintEvent(e)
        if not self._selecting:
            return
        p = QPainter(self)
        p.setPen(QPen(QColor(0, 220, 220), 2))
        p.setFont(QFont("Arial", 13, QFont.Bold))

        if not self._drag_mode:
            # ── click mode: fixed-size preview centred on cursor ──
            hint = f"Click to place  {self._roi_fw}×{self._roi_fh} px  tracker"
            rect = self._click_preview_rect()
            if rect:
                p.setPen(QPen(QColor(0, 220, 220), 2, Qt.DashLine))
                p.drawRect(rect)
                cx, cy = rect.center().x(), rect.center().y()
                p.setPen(QPen(QColor(0, 220, 220), 1))
                p.drawLine(cx - 8, cy, cx + 8, cy)
                p.drawLine(cx, cy - 8, cx, cy + 8)

            # ── snap-radius circle (shown when a snap mode is active) ──────
            if (self._snap_radius is not None and not self._mouse_pos.isNull()):
                info = self._scale_info()
                if info is not None:
                    r_w = max(4, int(self._snap_radius * info[0]))
                    mx, my = self._mouse_pos.x(), self._mouse_pos.y()
                    p.setPen(QPen(QColor(255, 200, 0, 200), 1, Qt.DashLine))
                    p.drawEllipse(mx - r_w, my - r_w, r_w * 2, r_w * 2)
        else:
            # ── drag mode: freeform rect while dragging ──
            hint = "Drag to draw ROI" if not self._dragging else ""
            if self._dragging and not self._drag_origin.isNull() and not self._mouse_pos.isNull():
                drag_rect = QRect(self._drag_origin, self._mouse_pos).normalized()
                p.setPen(QPen(QColor(0, 220, 220), 2, Qt.DashLine))
                p.drawRect(drag_rect)
                # corner crosshairs
                for corner in [drag_rect.topLeft(), drag_rect.bottomRight()]:
                    p.setPen(QPen(QColor(0, 220, 220), 1))
                    p.drawLine(corner.x() - 6, corner.y(), corner.x() + 6, corner.y())
                    p.drawLine(corner.x(), corner.y() - 6, corner.x(), corner.y() + 6)

        if hint:
            hint_rect = QRect(0, 6, self.width(), 28)
            p.fillRect(hint_rect, QColor(0, 0, 0, 140))
            p.setPen(QPen(QColor(0, 220, 220), 2))
            p.drawText(hint_rect, Qt.AlignCenter, hint)
        p.end()

    def show_frame(self, bgr_frame: np.ndarray):
        self._frame_size = (bgr_frame.shape[1], bgr_frame.shape[0])
        rgb  = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        img  = QImage(rgb.data.tobytes(), w, h, w * 3, QImage.Format_RGB888)
        pix  = QPixmap.fromImage(img).scaled(
            self.width(), self.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.setPixmap(pix)
        if self._selecting:
            self.update()

    # ── mouse events ──────────────────────────────────────────────────────────

    def mousePressEvent(self, e):
        if self._selecting and e.button() == Qt.LeftButton:
            if self._drag_mode:
                self._drag_origin = e.pos()
                self._mouse_pos   = e.pos()
                self._dragging    = True
                self.update()
            else:
                # click mode — emit immediately
                self._finish_selection()
                bbox = self._click_to_frame(e.pos())
                if bbox:
                    self.roi_selected.emit(bbox)
        else:
            super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._selecting:
            self._mouse_pos = e.pos()
            self.update()
        else:
            super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._selecting and self._drag_mode and e.button() == Qt.LeftButton and self._dragging:
            rect = QRect(self._drag_origin, e.pos()).normalized()
            self._finish_selection()
            if rect.width() < 4 or rect.height() < 4:
                # too small — let user try again
                self.start_roi_selection(drag=True)
                return
            bbox = self._widget_rect_to_frame(rect)
            if bbox:
                self.roi_selected.emit(bbox)
        else:
            super().mouseReleaseEvent(e)

    def _finish_selection(self):
        self._selecting  = False
        self._dragging   = False
        self.setCursor(Qt.ArrowCursor)
        self.setMouseTracking(False)
        self.update()

    # ── coordinate helpers ────────────────────────────────────────────────────

    def _scale_info(self):
        """Returns (scale, ox, oy, sx, sy) for widget↔frame mapping."""
        fw, fh = self._frame_size
        if fw <= 1 or fh <= 1:
            return None
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return None
        pw, ph = pix.width(), pix.height()
        if pw == 0 or ph == 0:
            return None
        ww, wh = self.width(), self.height()
        ox = (ww - pw) // 2
        oy = (wh - ph) // 2
        scale = pw / fw
        return scale, ox, oy, fw / pw, fh / ph

    def _click_preview_rect(self) -> QRect | None:
        if self._mouse_pos.isNull():
            return None
        info = self._scale_info()
        if info is None:
            return None
        scale = info[0]
        pw = max(4, int(self._roi_fw * scale))
        ph = max(4, int(self._roi_fh * scale))
        mx, my = self._mouse_pos.x(), self._mouse_pos.y()
        return QRect(mx - pw // 2, my - ph // 2, pw, ph)

    def _click_to_frame(self, pos: QPoint):
        info = self._scale_info()
        if info is None:
            return None
        _, ox, oy, sx, sy = info
        cx = int((pos.x() - ox) * sx)
        cy = int((pos.y() - oy) * sy)
        fw, fh = self._frame_size
        x = max(0, cx - self._roi_fw // 2)
        y = max(0, cy - self._roi_fh // 2)
        w = min(self._roi_fw, fw - x)
        h = min(self._roi_fh, fh - y)
        return (x, y, w, h)

    def _widget_rect_to_frame(self, rect: QRect):
        info = self._scale_info()
        if info is None:
            return None
        _, ox, oy, sx, sy = info
        fw, fh = self._frame_size
        x = max(0, int((rect.x() - ox) * sx))
        y = max(0, int((rect.y() - oy) * sy))
        w = max(1, int(rect.width()  * sx))
        h = max(1, int(rect.height() * sy))
        return (x, y, min(w, fw - x), min(h, fh - y))


# ─────────────────────────────────────────────────────────────────────────────
# MainWindow
# ─────────────────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, source, tracker_name: str = "csrt",
                 initial_preset: str | None = None):
        super().__init__()
        _label = tracker_name.upper()
        self.setWindowTitle(f"Tracker Lab — {_label}")
        self.setStyleSheet(_DARK_STYLE)
        self.resize(1440, 860)

        self._source           = source
        self._tracker_name     = tracker_name.lower()
        self._paused           = False
        self._last_results     = []
        self._last_result      = {}
        self._last_frame: np.ndarray | None = None
        self._first_frame_seen = False
        self._roi_clears_all   = True
        self._save_idx         = 0
        self._annotations      = {}
        self._thread           = None
        self._csrt_panel       = None
        self._det_enabled      = False
        self._last_det_boxes   = []   # persists for lifetime of window
        self._tab_name_map     = {}     # tracker_name -> tab index

        # ── build UI ──────────────────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(6)

        # Left column: video + frame slider + control bar
        left = QVBoxLayout()
        root.addLayout(left, stretch=1)

        self._video = VideoWidget()
        self._video.roi_selected.connect(self._on_roi_selected)
        left.addWidget(self._video, stretch=1)

        self._frame_slider = QSlider(Qt.Horizontal)
        self._frame_slider.setRange(0, 0)
        self._frame_slider.setFixedHeight(16)
        self._frame_slider.sliderMoved.connect(self._on_seek)
        left.addWidget(self._frame_slider)

        left.addLayout(self._build_control_bar())
        self._setup_shortcuts()

        # Right column: config footer + persistent tab widget
        right_wrap = QWidget()
        right_wrap.setFixedWidth(400)
        right_lay = QVBoxLayout(right_wrap)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(3)

        self._tabs = self._build_tracker_tabs()
        right_lay.addWidget(self._tabs, stretch=1)

        cfg_row = QHBoxLayout()
        cfg_row.setSpacing(4)
        save_def_btn = QPushButton("💾 Save as Default")
        save_def_btn.setToolTip("Write all current settings to config/default.json\n"
                                "— loaded automatically on next launch")
        save_def_btn.clicked.connect(self._save_user_default)
        factory_btn = QPushButton("↺ Factory Reset")
        factory_btn.setToolTip("Reset every setting back to built-in factory defaults")
        factory_btn.clicked.connect(self._apply_factory_defaults)
        cfg_row.addWidget(save_def_btn)
        cfg_row.addWidget(factory_btn)
        right_lay.addLayout(cfg_row)

        root.addWidget(right_wrap)

        # Status bar
        self._status = QStatusBar()
        self.setStatusBar(self._status)

        # Load user default config (widgets only — thread not started yet)
        self._load_user_default()

        # ── start thread for initial tracker ─────────────────────────────────
        self._start_thread(source, tracker_name)
        if initial_preset:
            self._load_preset_by_name(initial_preset)

    # ── tab panel (built once) ────────────────────────────────────────────────

    def _build_tracker_tabs(self) -> QTabWidget:
        try:
            from trackers import list_trackers
            available, unavailable = list_trackers()
        except Exception:
            available, unavailable = ["csrt"], {}

        tabs = QTabWidget()
        tabs.tabBar().setUsesScrollButtons(True)

        for name in available:
            if name == "csrt":
                widget = ControlPanel(initial_params=default_params())
                self._csrt_panel = widget
                # Forward params to whatever thread is current
                widget.params_changed.connect(self._on_csrt_params_changed)
                widget.annotations_changed.connect(self._on_annotations_changed)
            else:
                widget = self._build_config_tab(name)
            self._tab_name_map[name] = tabs.addTab(widget, name.upper())

        # Activate the initial tracker's tab without triggering currentChanged
        initial = self._tracker_name
        if initial in self._tab_name_map:
            tabs.blockSignals(True)
            tabs.setCurrentIndex(self._tab_name_map[initial])
            tabs.blockSignals(False)

        tabs.addTab(self._build_detection_tab(), "Detect")
        tabs.addTab(self._build_assist_tab(),    "Assist")

        tabs.currentChanged.connect(self._on_tracker_tab_changed)

        # Seed annotations from CSRT panel
        if self._csrt_panel and initial == "csrt":
            self._annotations = self._csrt_panel.get_annotations()
        else:
            self._annotations = {k: True for k in
                                 ("bbox", "conf_bar", "trail", "velocity",
                                  "kalman", "jump_overlay")}
        return tabs

    def _build_detection_tab(self) -> QWidget:
        """Detection settings panel (built once, lives in the tab widget)."""
        _S = "font-size: 11px; color: #aaa;"   # small label style

        def _row(label_text, widget):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(8)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(_S)
            h.addWidget(lbl)
            h.addWidget(widget)
            h.addStretch()
            return w

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(8, 10, 8, 8)
        lay.setSpacing(6)

        # ── enable/disable ────────────────────────────────────────────────────
        self._det_btn = QPushButton("🔍 Detection OFF")
        self._det_btn.setCheckable(True)
        self._det_btn.setToolTip("Toggle OBB detection model on/off")
        self._det_btn.toggled.connect(self._on_det_toggled)
        lay.addWidget(self._det_btn)

        from app.video_thread import _DET_MODEL_PATH
        path_lbl = QLabel(f"Model: {_DET_MODEL_PATH}")
        path_lbl.setStyleSheet("font-size: 10px; color: #555;")
        path_lbl.setWordWrap(True)
        lay.addWidget(path_lbl)

        lay.addSpacing(4)

        # ── confidence ────────────────────────────────────────────────────────
        self._det_conf_spin = QSpinBox()
        self._det_conf_spin.setRange(1, 99)
        self._det_conf_spin.setValue(25)
        self._det_conf_spin.setSuffix(" %")
        self._det_conf_spin.setFixedWidth(64)
        self._det_conf_spin.setToolTip("Minimum confidence to show a detection")
        self._det_conf_spin.valueChanged.connect(
            lambda v: self._thread and self._thread.set_det_conf(v / 100.0))
        lay.addWidget(_row("Confidence threshold:", self._det_conf_spin))

        # ── top N ─────────────────────────────────────────────────────────────
        self._det_max_spin = QSpinBox()
        self._det_max_spin.setRange(1, 200)
        self._det_max_spin.setValue(10)
        self._det_max_spin.setFixedWidth(56)
        self._det_max_spin.setToolTip("Show only the top N highest-confidence detections")
        lay.addWidget(_row("Max detections (top N):", self._det_max_spin))

        # ── detection cueing (snap on init) ───────────────────────────────────
        self._det_cue_btn = QPushButton("Cue Snap  OFF")
        self._det_cue_btn.setCheckable(True)
        self._det_cue_btn.setToolTip(
            "When ON: clicking to add a tracker snaps to the nearest detection\n"
            "box within Near Value pixels.\n"
            "AI Acquisition overrides this with an unlimited snap.")
        self._det_cue_btn.toggled.connect(
            lambda on: self._det_cue_btn.setText(
                "Cue Snap  ON" if on else "Cue Snap  OFF"))
        self._det_cue_btn.toggled.connect(lambda _: self._update_snap_display())
        lay.addWidget(self._det_cue_btn)

        # ── near val ─────────────────────────────────────────────────────────
        self._near_val_spin = QSpinBox()
        self._near_val_spin.setRange(10, 500)
        self._near_val_spin.setValue(60)
        self._near_val_spin.setSuffix(" px")
        self._near_val_spin.setFixedWidth(64)
        self._near_val_spin.setToolTip(
            "Max distance (frame pixels) from click to a detection box centre\n"
            "to auto-snap the new tracker onto that detection (cue snap radius)")
        self._near_val_spin.valueChanged.connect(lambda _: self._update_snap_display())
        lay.addWidget(_row("Near value (cue snap radius):", self._near_val_spin))

        lay.addSpacing(4)

        # ── annotation style ──────────────────────────────────────────────────
        ann_lbl = QLabel("Annotation style:")
        ann_lbl.setStyleSheet(_S)
        lay.addWidget(ann_lbl)

        self._det_corners_btn = QPushButton("⊞ Corner brackets")
        self._det_corners_btn.setCheckable(True)
        self._det_corners_btn.setChecked(True)
        self._det_corners_btn.setToolTip(
            "Checked → corner bracket marks  |  Unchecked → full outline polygon")
        self._det_corners_btn.toggled.connect(
            lambda on: self._det_corners_btn.setText(
                "⊞ Corner brackets" if on else "▭ Full outline"))
        lay.addWidget(self._det_corners_btn)

        lay.addStretch()
        return container

    def _build_assist_tab(self) -> QWidget:
        """Coasting / Acquisition Assist / Intelligent Assist controls (Features 2, 8, 9)."""
        _S  = "font-size: 11px; color: #aaa;"
        _SB = "font-size: 11px; color: #569cd6; font-weight: bold;"

        def _row(label_text, widget, tooltip=""):
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)
            lbl.setStyleSheet(_S)
            h.addWidget(lbl)
            h.addWidget(widget)
            h.addStretch()
            if tooltip:
                widget.setToolTip(tooltip)
            return w

        def _section(text):
            lbl = QLabel(text)
            lbl.setStyleSheet(_SB)
            return lbl

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(8, 10, 8, 8)
        lay.setSpacing(5)

        # ── Coasting ─────────────────────────────────────────────────────────
        lay.addWidget(_section("Coasting"))

        self._max_missed_spin = QSpinBox()
        self._max_missed_spin.setRange(1, 300)
        self._max_missed_spin.setValue(45)
        self._max_missed_spin.setSuffix(" frames")
        self._max_missed_spin.setFixedWidth(90)
        self._max_missed_spin.valueChanged.connect(
            lambda v: self._thread and self._thread.set_max_missed(v))
        lay.addWidget(_row("Max missed frames:", self._max_missed_spin,
                           "Tracker is dropped after this many consecutive missed frames\n"
                           "(coasting window). ~30 = 1 s at 30 fps"))

        lay.addSpacing(6)

        # ── Acquisition Assist ────────────────────────────────────────────────
        lay.addWidget(_section("Acquisition Assist  (on init)"))

        self._acq_btn = QPushButton("Acq Assist  OFF")
        self._acq_btn.setCheckable(True)
        self._acq_btn.setToolTip(
            "On tracker init, refine the bbox using Shi-Tomasi corner detection\n"
            "to find the tightest box around the dominant feature cluster.")
        self._acq_btn.toggled.connect(self._on_acq_toggled)
        lay.addWidget(self._acq_btn)

        self._acq_margin_spin = QDoubleSpinBox()
        self._acq_margin_spin.setRange(0.05, 1.00)
        self._acq_margin_spin.setSingleStep(0.05)
        self._acq_margin_spin.setDecimals(2)
        self._acq_margin_spin.setValue(0.30)
        self._acq_margin_spin.setFixedWidth(72)
        self._acq_margin_spin.valueChanged.connect(
            lambda _: self._on_acq_toggled(self._acq_btn.isChecked()))
        lay.addWidget(_row("Search margin:", self._acq_margin_spin,
                           "Expand the user bbox by this fraction in each direction\n"
                           "to search for corner features (0.30 = 30%)"))

        lay.addSpacing(6)

        # ── Intelligent Assist ────────────────────────────────────────────────
        lay.addWidget(_section("Intelligent Assist  (while tracking)"))

        self._ia_btn = QPushButton("Intel Assist  OFF")
        self._ia_btn.setCheckable(True)
        self._ia_btn.setToolTip(
            "Periodically re-runs acquisition assist when area_ratio drifts,\n"
            "migrating the tracker to a better bbox automatically.")
        self._ia_btn.toggled.connect(
            lambda on: (self._ia_btn.setText("Intel Assist  ON" if on else "Intel Assist  OFF"),
                        self._thread and self._thread.enable_intel_assist(on)))
        lay.addWidget(self._ia_btn)

        self._ia_drift_lo_spin = QDoubleSpinBox()
        self._ia_drift_lo_spin.setRange(0.10, 0.99)
        self._ia_drift_lo_spin.setSingleStep(0.05)
        self._ia_drift_lo_spin.setDecimals(2)
        self._ia_drift_lo_spin.setValue(0.60)
        self._ia_drift_lo_spin.setFixedWidth(64)
        self._ia_drift_lo_spin.valueChanged.connect(self._on_ia_drift_changed)
        lay.addWidget(_row("Drift low  (shrink):", self._ia_drift_lo_spin,
                           "area_ratio below this for N frames triggers re-acquisition"))

        self._ia_drift_hi_spin = QDoubleSpinBox()
        self._ia_drift_hi_spin.setRange(1.01, 8.00)
        self._ia_drift_hi_spin.setSingleStep(0.10)
        self._ia_drift_hi_spin.setDecimals(2)
        self._ia_drift_hi_spin.setValue(1.80)
        self._ia_drift_hi_spin.setFixedWidth(64)
        self._ia_drift_hi_spin.valueChanged.connect(self._on_ia_drift_changed)
        lay.addWidget(_row("Drift high (grow):", self._ia_drift_hi_spin,
                           "area_ratio above this for N frames triggers re-acquisition"))

        self._ia_trigger_spin = QSpinBox()
        self._ia_trigger_spin.setRange(1, 120)
        self._ia_trigger_spin.setValue(10)
        self._ia_trigger_spin.setSuffix(" frames")
        self._ia_trigger_spin.setFixedWidth(90)
        self._ia_trigger_spin.valueChanged.connect(
            lambda v: self._thread and self._thread.set_ia_trigger(v))
        lay.addWidget(_row("Trigger after:", self._ia_trigger_spin,
                           "Consecutive drift frames needed before re-acquiring"))

        self._ia_interval_spin = QSpinBox()
        self._ia_interval_spin.setRange(5, 300)
        self._ia_interval_spin.setValue(30)
        self._ia_interval_spin.setSuffix(" frames")
        self._ia_interval_spin.setFixedWidth(90)
        self._ia_interval_spin.valueChanged.connect(
            lambda v: self._thread and self._thread.set_ia_interval(v))
        lay.addWidget(_row("Min interval:", self._ia_interval_spin,
                           "Minimum frames between two IA re-acquisitions"))

        lay.addSpacing(6)

        # ── AI Acquisition ────────────────────────────────────────────────────
        lay.addWidget(_section("AI Acquisition  (detection-based reinit)"))

        ai_note = QLabel("Requires Detection ON  ·  snaps init + reinits every N frames")
        ai_note.setStyleSheet("font-size: 10px; color: #666;")
        ai_note.setWordWrap(True)
        lay.addWidget(ai_note)

        self._ai_acq_btn = QPushButton("AI Acquisition  OFF")
        self._ai_acq_btn.setCheckable(True)
        self._ai_acq_btn.setToolTip(
            "On tracker init: snap to nearest detection box.\n"
            "While tracking: reinit tracker onto best-matching detection\n"
            "every N frames (requires Detection to be enabled).")
        self._ai_acq_btn.toggled.connect(self._on_ai_acq_toggled)
        lay.addWidget(self._ai_acq_btn)

        self._ai_acq_interval_spin = QSpinBox()
        self._ai_acq_interval_spin.setRange(1, 300)
        self._ai_acq_interval_spin.setValue(30)
        self._ai_acq_interval_spin.setSuffix(" frames")
        self._ai_acq_interval_spin.setFixedWidth(90)
        self._ai_acq_interval_spin.valueChanged.connect(
            lambda _: self._on_ai_acq_toggled(self._ai_acq_btn.isChecked()))
        lay.addWidget(_row("Reinit every:", self._ai_acq_interval_spin,
                           "Reinitialise each tracker onto the matching detection\n"
                           "box every this many frames"))

        self._ai_acq_iou_spin = QDoubleSpinBox()
        self._ai_acq_iou_spin.setRange(0.01, 0.99)
        self._ai_acq_iou_spin.setSingleStep(0.05)
        self._ai_acq_iou_spin.setDecimals(2)
        self._ai_acq_iou_spin.setValue(0.10)
        self._ai_acq_iou_spin.setFixedWidth(64)
        self._ai_acq_iou_spin.valueChanged.connect(
            lambda _: self._on_ai_acq_toggled(self._ai_acq_btn.isChecked()))
        lay.addWidget(_row("Min IoU to accept:", self._ai_acq_iou_spin,
                           "Detection box must overlap current tracker box by at\n"
                           "least this IoU fraction to trigger a reinit"))

        lay.addStretch()
        return container

    def _on_acq_toggled(self, enabled: bool):
        self._acq_btn.setText("Acq Assist  ON" if enabled else "Acq Assist  OFF")
        if self._thread:
            self._thread.enable_acq_assist(enabled,
                                            self._acq_margin_spin.value())

    def _on_ia_drift_changed(self):
        if self._thread:
            self._thread.set_ia_drift(self._ia_drift_lo_spin.value(),
                                       self._ia_drift_hi_spin.value())

    def _on_ai_acq_toggled(self, enabled: bool):
        self._ai_acq_btn.setText(
            "AI Acquisition  ON" if enabled else "AI Acquisition  OFF")
        self._update_snap_display()
        if self._thread:
            self._thread.enable_ai_acq(
                enabled,
                self._ai_acq_interval_spin.value(),
                self._ai_acq_iou_spin.value())

    def _build_config_tab(self, tracker_name: str) -> QWidget:
        """Editable config-file panel for non-CSRT trackers."""
        config_path = Path(__file__).parent.parent / "configs" / f"{tracker_name}.yaml"

        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        note = QLabel(f"Config file:  configs/{tracker_name}.yaml")
        note.setStyleSheet("color:#569cd6; font-size:11px;")
        lay.addWidget(note)

        editor = QTextEdit()
        editor.setObjectName(f"config_editor_{tracker_name}")
        if config_path.exists():
            editor.setPlainText(config_path.read_text())
        else:
            editor.setPlainText(f"# No config file found for {tracker_name}")
            editor.setReadOnly(True)
        lay.addWidget(editor, stretch=1)

        btn_row = QHBoxLayout()
        save_btn = QPushButton("Save Config")
        save_btn.setToolTip(f"Write changes back to configs/{tracker_name}.yaml")
        save_btn.clicked.connect(
            lambda: self._save_config(tracker_name, editor, config_path))
        reinit_btn = QPushButton("Reinit Tracker")
        reinit_btn.setToolTip("Reinitialise the active tracker with saved config")
        reinit_btn.clicked.connect(self._on_reselect)
        btn_row.addWidget(save_btn)
        btn_row.addWidget(reinit_btn)
        lay.addLayout(btn_row)

        return container

    def _build_unavailable_tab(self, name: str, reason: str) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 10, 10, 10)
        lbl = QLabel(f"{name.upper()} is not available.\n\n{reason}")
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color:#888; font-size:11px;")
        lay.addWidget(lbl)
        lay.addStretch()
        return w

    # ── switch tracker (tab click) ────────────────────────────────────────────

    def _on_tracker_tab_changed(self, idx: int):
        name = next((n for n, i in self._tab_name_map.items() if i == idx), None)
        if name and name != self._tracker_name:
            self._start_thread(self._source, name)

    def _start_thread(self, source, tracker_name: str):
        """Stop old thread and start a fresh one for the given tracker."""
        if self._thread is not None:
            self._thread.request_stop()
            self._thread.wait(2000)
            self._thread = None

        self._source           = source
        self._tracker_name     = tracker_name
        self._last_results     = []
        self._last_result      = {}
        self._last_frame       = None
        self._first_frame_seen = False
        self._paused           = False
        self._pause_btn.setChecked(False)
        self._pause_btn.setText("⏸ Pause")
        self._frame_slider.setRange(0, 0)

        self.setWindowTitle(f"Tracker Lab — {tracker_name.upper()}")
        self._status.showMessage("Ready — click Reselect ROI to begin tracking")

        if tracker_name == "csrt" and self._csrt_panel:
            self._annotations = self._csrt_panel.get_annotations()
        else:
            self._annotations = {k: True for k in
                                 ("bbox", "conf_bar", "trail", "velocity",
                                  "kalman", "jump_overlay")}

        initial_params = (self._csrt_panel.get_params()
                          if self._csrt_panel else default_params())
        self._thread = VideoThread(source, tracker_name=tracker_name,
                                   params=initial_params)
        self._thread.frame_ready.connect(self._on_frame_ready)
        self._thread.stats_updated.connect(self._on_stats_updated)
        self._thread.tracker_lost.connect(
            lambda i, reason: self._status.showMessage(
                f"T{i+1} LOST — {reason}"))
        self._thread.tracker_reinit.connect(
            lambda i: self._status.showMessage(f"Tracker {i+1} initialised"))
        self._thread.start()

        # Restore detection state across thread restarts
        if self._det_enabled:
            self._thread.set_det_conf(self._det_conf_spin.value() / 100.0)
            self._thread.enable_detection(True)
        self._apply_assist_to_thread()
        self._save_session()

    def _apply_assist_to_thread(self):
        """Push Assist-tab settings to the current thread (excludes acq_assist)."""
        if self._thread is None:
            return
        self._thread.set_max_missed(self._max_missed_spin.value())
        # acq_assist is intentionally excluded here — it is only applied when the
        # user explicitly toggles the button via _on_acq_toggled, never on thread start,
        # to prevent the saved config from silently shifting every ROI placement.
        self._thread.enable_intel_assist(self._ia_btn.isChecked())
        self._thread.set_ia_drift(self._ia_drift_lo_spin.value(),
                                   self._ia_drift_hi_spin.value())
        self._thread.set_ia_trigger(self._ia_trigger_spin.value())
        self._thread.set_ia_interval(self._ia_interval_spin.value())
        self._thread.enable_ai_acq(self._ai_acq_btn.isChecked(),
                                    self._ai_acq_interval_spin.value(),
                                    self._ai_acq_iou_spin.value())

    # ── config save ───────────────────────────────────────────────────────────

    def _save_config(self, tracker_name: str, editor: QTextEdit, path: Path):
        try:
            path.write_text(editor.toPlainText())
            self._status.showMessage(
                f"Config saved: {path.name}  — click Reinit to apply")
        except Exception as ex:
            self._status.showMessage(f"Save failed: {ex}")

    # ── control bar ───────────────────────────────────────────────────────────

    def _build_control_bar(self) -> QHBoxLayout:
        bar = QHBoxLayout()
        bar.setSpacing(6)

        self._pause_btn = QPushButton("⏸ Pause")
        self._pause_btn.setCheckable(True)
        self._pause_btn.toggled.connect(self._on_pause_toggled)
        bar.addWidget(self._pause_btn)

        step_back = QPushButton("◀ Step")
        step_back.clicked.connect(lambda: self._thread and self._thread.step(-1))
        bar.addWidget(step_back)

        step_fwd = QPushButton("Step ▶")
        step_fwd.clicked.connect(lambda: self._thread and self._thread.step(1))
        bar.addWidget(step_fwd)

        reselect = QPushButton("⊕ Reselect ROI")
        reselect.setObjectName("dangerBtn")
        reselect.setToolTip("Clear all trackers and draw a new one")
        reselect.clicked.connect(self._on_reselect)
        bar.addWidget(reselect)

        self._add_btn = QPushButton("＋ Add Tracker")
        self._add_btn.setToolTip("Add a tracker while video runs (max 4)")
        self._add_btn.clicked.connect(self._on_add_tracker)
        bar.addWidget(self._add_btn)

        self._tracker_combo = QComboBox()
        self._tracker_combo.setFixedWidth(72)
        self._tracker_combo.setToolTip("Select tracker to remove")
        bar.addWidget(self._tracker_combo)

        remove_btn = QPushButton("✕ Remove")
        remove_btn.setObjectName("dangerBtn")
        remove_btn.setToolTip("Remove selected tracker")
        remove_btn.clicked.connect(self._on_remove_tracker)
        bar.addWidget(remove_btn)

        bar.addWidget(QLabel("W:"))
        self._roi_w_spin = QSpinBox()
        self._roi_w_spin.setRange(10, 1920)
        self._roi_w_spin.setValue(VideoWidget.DEFAULT_ROI_W)
        self._roi_w_spin.setSuffix(" px")
        self._roi_w_spin.setFixedWidth(72)
        self._roi_w_spin.valueChanged.connect(self._on_roi_size_changed)
        bar.addWidget(self._roi_w_spin)

        bar.addWidget(QLabel("H:"))
        self._roi_h_spin = QSpinBox()
        self._roi_h_spin.setRange(10, 1080)
        self._roi_h_spin.setValue(VideoWidget.DEFAULT_ROI_H)
        self._roi_h_spin.setSuffix(" px")
        self._roi_h_spin.setFixedWidth(72)
        self._roi_h_spin.valueChanged.connect(self._on_roi_size_changed)
        bar.addWidget(self._roi_h_spin)

        bar.addWidget(QLabel("Step:"))
        self._nudge_spin = QSpinBox()
        self._nudge_spin.setRange(1, 50)
        self._nudge_spin.setValue(5)
        self._nudge_spin.setSuffix(" px")
        self._nudge_spin.setFixedWidth(62)
        self._nudge_spin.setToolTip("Arrow-key nudge step size")
        bar.addWidget(self._nudge_spin)

        save_btn = QPushButton("💾 Save Frame")
        save_btn.clicked.connect(self._on_save_frame)
        bar.addWidget(save_btn)

        bar.addStretch()

        change_btn = QPushButton("⚙ Change…")
        change_btn.setToolTip("Change video source or tracker")
        change_btn.clicked.connect(self._on_change)
        bar.addWidget(change_btn)

        return bar

    # ── slots ─────────────────────────────────────────────────────────────────

    def _compute_ai_assist(self, results: list, det_boxes: list) -> list:
        """
        Feature 13: mark each tracker result with ai_assist=True when its bbox
        overlaps a detection box (IoU > 0.2) while detection is enabled.
        """
        if not self._det_enabled or not det_boxes:
            return results
        augmented = []
        for r in results:
            r2 = dict(r)
            r2['ai_assist'] = False
            if r.get('ok'):
                x, y, w, h = r['bbox']
                for poly in det_boxes:
                    pts = np.array(poly, dtype=np.int32)
                    dx, dy, dw, dh = cv2.boundingRect(pts)
                    if _iou_xywh((x, y, w, h), (dx, dy, dw, dh)) > 0.10:
                        r2['ai_assist'] = True
                        break
            augmented.append(r2)
        return augmented

    @pyqtSlot(np.ndarray, list, list)
    def _on_frame_ready(self, frame: np.ndarray, results: list, det_boxes: list):
        self._last_frame    = frame
        self._last_results  = results
        self._last_result   = results[0] if results else {}
        self._last_det_boxes = det_boxes
        results_aug = self._compute_ai_assist(results, det_boxes)
        annotated = apply_annotations_multi(frame, results_aug, self._annotations)
        if det_boxes:
            draw_detections(annotated, det_boxes,
                            max_dets=self._det_max_spin.value(),
                            corners_only=self._det_corners_btn.isChecked())
        self._video.show_frame(annotated)

        # Auto-trigger ROI selection on very first frame
        if not self._first_frame_seen:
            self._first_frame_seen = True
            QTimer.singleShot(200, self._on_reselect)

    @pyqtSlot(dict)
    def _on_stats_updated(self, stats: dict):
        total = stats.get("total_frames", 0)
        fn    = stats.get("frame_no", 0)
        n     = stats.get("tracker_count", 0)
        if total > 0:
            self._frame_slider.setMaximum(total - 1)
            self._frame_slider.blockSignals(True)
            self._frame_slider.setValue(min(fn, total - 1))
            self._frame_slider.blockSignals(False)

        self._add_btn.setEnabled(n < 4)

        # Keep combo in sync with active tracker count
        current = self._tracker_combo.currentIndex()
        self._tracker_combo.blockSignals(True)
        self._tracker_combo.clear()
        for i in range(n):
            self._tracker_combo.addItem(f"T{i + 1}")
        self._tracker_combo.setCurrentIndex(max(0, min(current, n - 1)) if n > 0 else -1)
        self._tracker_combo.blockSignals(False)
        self._tracker_combo.setEnabled(n > 0)

        ok_str = "TRACKING" if self._last_result.get("ok") else ("LOST" if n else "NO TRACKER")
        tracker_str = f"  |  {n}/4 trackers" if n else ""
        self._status.showMessage(
            f"{ok_str}  |  FPS {stats.get('fps',0):.1f}  "
            f"|  {stats.get('track_ms',0):.1f} ms/frame  "
            f"|  Frame {fn}" + (f"/{total}" if total else "") + tracker_str
        )
        if self._tracker_name == "csrt" and self._csrt_panel:
            self._csrt_panel.update_stats(stats, self._last_result)

    def _update_snap_display(self):
        """Update the snap-radius circle on the video widget to match current settings."""
        snap_active = (
            (self._ai_acq_btn.isChecked() or self._det_cue_btn.isChecked())
            and self._det_enabled
        )
        self._video.set_snap_radius(self._near_val_spin.value() if snap_active else None)

    def _on_det_toggled(self, enabled: bool):
        self._det_enabled = enabled
        self._det_btn.setText("🔍 Detection ON" if enabled else "🔍 Detection OFF")
        if self._thread:
            self._thread.set_det_conf(self._det_conf_spin.value() / 100.0)
            self._thread.enable_detection(enabled)
        self._update_snap_display()

    def _on_csrt_params_changed(self, params: dict):
        if self._tracker_name == "csrt" and self._thread:
            self._thread.set_params(params)

    def _on_change(self):
        from app.launch_dialog import LaunchDialog
        dlg = LaunchDialog(self)
        if isinstance(self._source, str):
            dlg._file_edit.setText(self._source)
        elif isinstance(self._source, int):
            dlg._webcam_chk.setChecked(True)
            dlg._cam_spin.setValue(self._source)
        for i in range(dlg._tracker_combo.count()):
            if dlg._tracker_combo.itemData(i) == self._tracker_name:
                dlg._tracker_combo.setCurrentIndex(i)
                break
        if dlg.exec_() == LaunchDialog.Accepted:
            new_tracker = dlg.tracker_name
            # Switch tab to match chosen tracker
            if new_tracker in self._tab_name_map:
                self._tabs.blockSignals(True)
                self._tabs.setCurrentIndex(self._tab_name_map[new_tracker])
                self._tabs.blockSignals(False)
            self._start_thread(dlg.source, new_tracker)

    def _on_pause_toggled(self, paused: bool):
        self._paused = paused
        self._pause_btn.setText("▶ Resume" if paused else "⏸ Pause")
        if self._thread:
            self._thread.set_paused(paused)

    def _on_seek(self, value: int):
        if self._thread:
            self._thread.seek(value)

    def _on_reselect(self):
        """Clear all trackers and draw one new ROI."""
        self._roi_clears_all = True
        if self._paused:
            self._status.showMessage("Drag to draw ROI…")
        else:
            self._status.showMessage("Click to place ROI…")
        self._update_snap_display()
        self._video.start_roi_selection(drag=self._paused)

    def _on_add_tracker(self):
        """Add a tracker without stopping existing ones."""
        self._roi_clears_all = False
        if self._paused:
            self._status.showMessage("Drag to add tracker…")
        else:
            self._status.showMessage("Click to add tracker…")
        self._update_snap_display()
        self._video.start_roi_selection(drag=self._paused)

    def _on_remove_tracker(self):
        idx = self._tracker_combo.currentIndex()
        if idx >= 0:
            self._thread.remove_tracker(idx)

    def _on_roi_size_changed(self):
        self._video.set_roi_size(self._roi_w_spin.value(), self._roi_h_spin.value())

    def _on_roi_selected(self, bbox: tuple):
        if self._ai_acq_btn.isChecked() and self._det_enabled and self._last_det_boxes:
            # AI Acquisition: snap to nearest detection, no radius limit
            bbox = self._snap_to_nearest_detection(bbox)
        elif self._det_cue_btn.isChecked() and self._det_enabled and self._last_det_boxes:
            # Cue Snap: snap within NearVal radius only
            bbox = self._snap_to_detection(bbox)
        # else: use click bbox exactly as drawn — no auto-snap
        if self._roi_clears_all:
            self._thread.set_bbox(bbox)
        else:
            self._thread.add_tracker(bbox)

    def _snap_to_nearest_detection(self, bbox: tuple) -> tuple:
        """AI Acq init: snap to the nearest detection within near_val radius."""
        cx = bbox[0] + bbox[2] // 2
        cy = bbox[1] + bbox[3] // 2
        near_val = self._near_val_spin.value()
        best_dist = float('inf')
        best_bbox = None
        for poly in self._last_det_boxes:
            pts = np.array(poly, dtype=np.int32)
            dx, dy, dw, dh = cv2.boundingRect(pts)
            dcx, dcy = dx + dw // 2, dy + dh // 2
            dist = ((cx - dcx) ** 2 + (cy - dcy) ** 2) ** 0.5
            if dist < near_val and dist < best_dist:
                best_dist = dist
                best_bbox = (dx, dy, dw, dh)
        if best_bbox is not None:
            self._status.showMessage(
                f"AI Acq: snapped to detection  (dist={best_dist:.0f} px)")
        else:
            self._status.showMessage("AI Acq: no detection nearby — tracking click position")
        return best_bbox if best_bbox is not None else bbox

    def _snap_to_detection(self, bbox: tuple) -> tuple:
        """
        Detection Track Cueing (Feature 11):
        If detection is ON and a detection box centre is within near_val pixels
        of the click centre, replace bbox with that detection's axis-aligned bbox.
        """
        if not self._det_enabled or not self._last_det_boxes:
            return bbox
        cx = bbox[0] + bbox[2] // 2
        cy = bbox[1] + bbox[3] // 2
        near_val = self._near_val_spin.value()
        best_dist = float('inf')
        best_bbox = None
        for poly in self._last_det_boxes:
            pts = np.array(poly, dtype=np.int32)
            dx, dy, dw, dh = cv2.boundingRect(pts)
            dcx, dcy = dx + dw // 2, dy + dh // 2
            dist = ((cx - dcx) ** 2 + (cy - dcy) ** 2) ** 0.5
            if dist < near_val and dist < best_dist:
                best_dist = dist
                best_bbox = (dx, dy, dw, dh)
        if best_bbox is not None:
            self._status.showMessage(
                f"Snapped to detection  (dist={best_dist:.0f} px)")
        return best_bbox if best_bbox is not None else bbox

    def _on_annotations_changed(self, ann: dict):
        self._annotations = ann

    def _on_save_frame(self):
        if self._last_frame is None:
            return
        results_aug = self._compute_ai_assist(self._last_results, self._last_det_boxes)
        annotated = apply_annotations_multi(self._last_frame, results_aug, self._annotations)
        if self._last_det_boxes:
            draw_detections(annotated, self._last_det_boxes,
                            max_dets=self._det_max_spin.value(),
                            corners_only=self._det_corners_btn.isChecked())
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Frame", f"frame_{self._save_idx:04d}.png",
            "PNG Images (*.png);;JPEG (*.jpg)")
        if path:
            cv2.imwrite(path, annotated)
            self._save_idx += 1
            self._status.showMessage(f"Saved: {path}")

    # ── preset helpers ────────────────────────────────────────────────────────

    def _load_preset_by_name(self, name: str):
        import json, os
        from app.param_defs import default_params as dp
        preset_path = Path(__file__).parent / "presets" / f"{name}.json"
        if not preset_path.exists():
            return
        try:
            with open(preset_path) as f:
                data = json.load(f)
            merged = {**data.get("csrt",{}), **data.get("jump_detector",{}), **data.get("kalman",{})}
            if self._csrt_panel:
                self._csrt_panel.apply_params(merged)
            self._thread.set_params({**dp(), **merged})
        except Exception:
            pass

    # ── cleanup ───────────────────────────────────────────────────────────────

    def _setup_shortcuts(self):
        from PyQt5.QtWidgets import QShortcut
        from PyQt5.QtGui import QKeySequence
        QShortcut(QKeySequence(Qt.Key_Space), self).activated.connect(
            self._pause_btn.toggle)
        for key, dx, dy in [(Qt.Key_Left, -1, 0), (Qt.Key_Right, 1, 0),
                            (Qt.Key_Up, 0, -1),   (Qt.Key_Down, 0, 1)]:
            QShortcut(QKeySequence(key), self).activated.connect(
                lambda dx=dx, dy=dy: self._nudge_active(dx, dy))

    def _nudge_active(self, dx: int, dy: int):
        """Nudge the selected tracker; skips if any input widget has keyboard focus."""
        fw = QApplication.focusWidget()
        if isinstance(fw, (QAbstractSpinBox, QSlider, QTextEdit, QLineEdit)):
            return
        idx = self._tracker_combo.currentIndex()
        if idx >= 0 and self._thread:
            step = self._nudge_spin.value()
            self._thread.nudge_tracker(idx, dx * step, dy * step)

    # ── default config ────────────────────────────────────────────────────────

    def _gather_config(self) -> dict:
        """Collect every UI setting into a serialisable dict."""
        data: dict = {}
        if self._csrt_panel:
            data["csrt"]        = self._csrt_panel.get_params()
            data["annotations"] = self._csrt_panel.get_annotations()
        data["session"] = {
            "source":    str(self._source),
            "is_webcam": isinstance(self._source, int),
            "tracker":   self._tracker_name,
        }
        data["detection"] = {
            "conf_pct":    self._det_conf_spin.value(),
            "max_dets":    self._det_max_spin.value(),
            "corners_only": self._det_corners_btn.isChecked(),
            "near_val":    self._near_val_spin.value(),
            "cue_snap":    self._det_cue_btn.isChecked(),
        }
        data["assist"] = {
            "max_missed":        self._max_missed_spin.value(),
            "acq_assist":        self._acq_btn.isChecked(),
            "acq_margin":        self._acq_margin_spin.value(),
            "intel_assist":      self._ia_btn.isChecked(),
            "ia_drift_lo":       self._ia_drift_lo_spin.value(),
            "ia_drift_hi":       self._ia_drift_hi_spin.value(),
            "ia_trigger_frames": self._ia_trigger_spin.value(),
            "ia_min_interval":   self._ia_interval_spin.value(),
            "ai_acq":            self._ai_acq_btn.isChecked(),
            "ai_acq_interval":   self._ai_acq_interval_spin.value(),
            "ai_acq_iou_min":    self._ai_acq_iou_spin.value(),
        }
        data["roi"] = {
            "width":      self._roi_w_spin.value(),
            "height":     self._roi_h_spin.value(),
            "nudge_step": self._nudge_spin.value(),
        }
        return data

    def _apply_config(self, data: dict):
        """Apply a config dict to all UI widgets (no signal emissions needed)."""
        # CSRT params
        if self._csrt_panel and "csrt" in data:
            self._csrt_panel.apply_params(data["csrt"])
        if self._csrt_panel and "annotations" in data:
            self._csrt_panel.apply_annotations(data["annotations"])
            self._annotations = self._csrt_panel.get_annotations()

        # Detection tab
        det = data.get("detection", {})
        if "conf_pct"    in det: self._det_conf_spin.setValue(int(det["conf_pct"]))
        if "max_dets"    in det: self._det_max_spin.setValue(int(det["max_dets"]))
        if "corners_only"in det: self._det_corners_btn.setChecked(bool(det["corners_only"]))
        if "near_val"    in det: self._near_val_spin.setValue(int(det["near_val"]))
        if "cue_snap"    in det: self._det_cue_btn.setChecked(bool(det["cue_snap"]))

        # Assist tab
        ast = data.get("assist", {})
        if "max_missed"       in ast: self._max_missed_spin.setValue(int(ast["max_missed"]))
        if "acq_assist"       in ast: self._acq_btn.setChecked(bool(ast["acq_assist"]))
        if "acq_margin"       in ast: self._acq_margin_spin.setValue(float(ast["acq_margin"]))
        if "intel_assist"     in ast: self._ia_btn.setChecked(bool(ast["intel_assist"]))
        if "ia_drift_lo"      in ast: self._ia_drift_lo_spin.setValue(float(ast["ia_drift_lo"]))
        if "ia_drift_hi"      in ast: self._ia_drift_hi_spin.setValue(float(ast["ia_drift_hi"]))
        if "ia_trigger_frames"in ast: self._ia_trigger_spin.setValue(int(ast["ia_trigger_frames"]))
        if "ia_min_interval"  in ast: self._ia_interval_spin.setValue(int(ast["ia_min_interval"]))
        if "ai_acq"           in ast: self._ai_acq_btn.setChecked(bool(ast["ai_acq"]))
        if "ai_acq_interval"  in ast: self._ai_acq_interval_spin.setValue(int(ast["ai_acq_interval"]))
        if "ai_acq_iou_min"   in ast: self._ai_acq_iou_spin.setValue(float(ast["ai_acq_iou_min"]))

        # ROI / control bar
        roi = data.get("roi", {})
        if "width"      in roi: self._roi_w_spin.setValue(int(roi["width"]))
        if "height"     in roi: self._roi_h_spin.setValue(int(roi["height"]))
        if "nudge_step" in roi: self._nudge_spin.setValue(int(roi["nudge_step"]))
        self._on_roi_size_changed()

    def _save_session(self):
        """Auto-save last source + tracker for next startup (silent)."""
        import json
        try:
            _SESSION_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_SESSION_PATH, "w") as f:
                json.dump({
                    "source":    str(self._source),
                    "is_webcam": isinstance(self._source, int),
                    "tracker":   self._tracker_name,
                }, f, indent=2)
        except Exception:
            pass

    def _save_user_default(self):
        import json
        try:
            _CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(_CONFIG_PATH, "w") as f:
                json.dump(self._gather_config(), f, indent=2)
            self._status.showMessage(f"Default config saved → {_CONFIG_PATH}")
        except Exception as ex:
            self._status.showMessage(f"Config save failed: {ex}")

    def _load_user_default(self):
        import json
        if not _CONFIG_PATH.exists():
            return
        try:
            with open(_CONFIG_PATH) as f:
                self._apply_config(json.load(f))
        except Exception as ex:
            print(f"[config] load failed: {ex}")

    def _apply_factory_defaults(self):
        self._apply_config({
            "csrt":        default_params(),
            "annotations": {k: d for k, _, d in ANNOTATION_DEFS},
            "detection": {
                "conf_pct": 25, "max_dets": 10, "corners_only": True,
                "near_val": 60, "cue_snap": False,
            },
            "assist": {
                "max_missed": 45, "acq_assist": False, "acq_margin": 0.30,
                "intel_assist": False, "ia_drift_lo": 0.60, "ia_drift_hi": 1.80,
                "ia_trigger_frames": 10, "ia_min_interval": 30,
                "ai_acq": False, "ai_acq_interval": 30, "ai_acq_iou_min": 0.10,
            },
            "roi": {"width": 120, "height": 80, "nudge_step": 5},
        })
        self._apply_assist_to_thread()
        self._status.showMessage("Factory defaults applied")

    def closeEvent(self, e):
        self._thread.request_stop()
        self._thread.wait(2000)
        e.accept()
