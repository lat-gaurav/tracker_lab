"""
graph_panel.py  —  Real-time pyqtgraph plots embedded in the control panel.

Four stacked plots:
  1. NCC Confidence       (0–1)
  2. Area Scale History   (ratio vs init)
  3. Jump: dist ratio     (with threshold line)
  4. Jump: IoU            (with threshold line)
"""
import pyqtgraph as pg
from PyQt5.QtCore    import Qt
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QLabel
from PyQt5.QtGui     import QColor

pg.setConfigOptions(antialias=True, foreground="#888888", background="#1a1a1a")


# colour palette
_CONF_PEN   = pg.mkPen("#00dc64", width=1.5)
_SCALE_PEN  = pg.mkPen("#00c8ff", width=1.5)
_DIST_PEN   = pg.mkPen("#ff6060", width=1.5)
_IOU_PEN    = pg.mkPen("#60e060", width=1.5)
_THRESH_PEN = pg.mkPen("#888800", width=1, style=Qt.DashLine)
_REF_PEN    = pg.mkPen("#555555", width=1, style=Qt.DashLine)


def _make_plot(title: str, y_min: float, y_max: float,
               left_label: str = "") -> pg.PlotWidget:
    pw = pg.PlotWidget()
    pw.setBackground("#1a1a1a")
    pw.setTitle(title, color="#999999", size="9pt")
    pw.setYRange(y_min, y_max, padding=0.05)
    pw.setMaximumHeight(90)
    pw.showGrid(x=False, y=True, alpha=0.15)
    pw.getAxis("bottom").setStyle(tickLength=3)
    pw.getAxis("left").setStyle(tickLength=3, tickTextWidth=28)
    pw.getAxis("left").setWidth(32)
    if left_label:
        pw.setLabel("left", left_label, color="#666666", size="7pt")
    return pw


class GraphPanel(QWidget):
    """Vertically stacked real-time plots; call `update(result)` each frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        # 1 — Confidence
        self._conf_pw  = _make_plot("NCC Confidence", 0., 1., "conf")
        self._conf_ref = self._conf_pw.addLine(y=0.35, pen=_THRESH_PEN)
        self._conf_c   = self._conf_pw.plot(pen=_CONF_PEN)
        layout.addWidget(self._conf_pw)

        # 2 — Scale
        self._scale_pw  = _make_plot("Area Scale (vs init)", 0., 2., "ratio")
        self._scale_ref = self._scale_pw.addLine(y=1.0, pen=_REF_PEN)
        self._scale_c   = self._scale_pw.plot(pen=_SCALE_PEN)
        layout.addWidget(self._scale_pw)

        # 3 — Jump dist ratio
        self._dist_pw   = _make_plot("Jump: dist ratio", 0., 1.2, "dist")
        self._dist_thresh_line = self._dist_pw.addLine(y=0.35, pen=_THRESH_PEN)
        self._dist_c    = self._dist_pw.plot(pen=_DIST_PEN)
        layout.addWidget(self._dist_pw)

        # 4 — IoU
        self._iou_pw    = _make_plot("Jump: IoU", 0., 1., "iou")
        self._iou_thresh_line = self._iou_pw.addLine(y=0.35, pen=_THRESH_PEN)
        self._iou_c     = self._iou_pw.plot(pen=_IOU_PEN)
        layout.addWidget(self._iou_pw)

        self._dist_thresh = 0.35
        self._iou_thresh  = 0.35

    # ── update ────────────────────────────────────────────────────────────────

    def update_data(self, result: dict):
        conf  = result.get("conf_history",  [])
        scale = result.get("scale_history", [])
        dist  = result.get("dist_history",  [])
        iou   = result.get("iou_history",   [])

        if conf:  self._conf_c.setData(conf)
        if scale: self._scale_c.setData(scale)
        if dist:  self._dist_c.setData(dist)
        if iou:   self._iou_c.setData(iou)

        # auto-range scale plot around actual data
        if scale:
            lo = max(0., min(scale) * 0.9)
            hi = max(1.1, max(scale) * 1.1)
            self._scale_pw.setYRange(lo, hi, padding=0)

        # auto-range dist plot
        if dist:
            hi = max(self._dist_thresh * 1.5, max(dist) * 1.1, 0.1)
            self._dist_pw.setYRange(0, hi, padding=0)

    def set_thresholds(self, dist_thresh: float, iou_thresh: float):
        """Keep threshold lines in sync with jump detector sliders."""
        if dist_thresh != self._dist_thresh:
            self._dist_thresh = dist_thresh
            self._dist_thresh_line.setValue(dist_thresh)
        if iou_thresh != self._iou_thresh:
            self._iou_thresh = iou_thresh
            self._iou_thresh_line.setValue(iou_thresh)
