"""
video_thread.py  —  VideoThread running CSRT in a background QThread.

Thread-safety strategy
----------------------
All param / control updates from the UI thread go through a threading.Lock-
protected dict (`_pending`).  The run() loop polls it at the top of every
frame.  Qt signals carry results back to the UI thread via auto (queued)
connections.
"""
import threading
import time
from typing import List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import QThread, pyqtSignal

from app.tracker_core import CSRTWrapper
from app.param_defs   import default_params


# ── Generic wrapper for non-CSRT trackers ────────────────────────────────────

class _GenericTrackerWrapper:
    """
    Thin adapter around any TrackerBase so VideoThread can treat it
    the same as CSRTWrapper.  Returns a minimal result dict;
    all CSRT-specific fields are empty/zero.
    """
    MAX_TRAIL = 40

    def __init__(self, tracker_name: str):
        from trackers import get_tracker
        self._tracker   = get_tracker(tracker_name)
        self.bbox: Optional[tuple] = None
        self._trail: List[tuple]   = []
        self._init_area: float     = 1.0

    def init(self, frame: np.ndarray, bbox: tuple, params: dict) -> None:
        self.bbox       = bbox
        self._init_area = float(max(1, bbox[2] * bbox[3]))
        self._trail.clear()
        self._tracker.init(frame, bbox)

    def update(self, frame: np.ndarray, frame_no: int = 0) -> dict:
        ok, box = self._tracker.update(frame)
        if ok:
            x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])
            fh, fw = frame.shape[:2]
            x = max(0, min(x, fw - 1)); y = max(0, min(y, fh - 1))
            w = max(1, min(w, fw - x)); h = max(1, min(h, fh - y))
            self.bbox = (x, y, w, h)
            cx, cy = x + w // 2, y + h // 2
            self._trail.append((cx, cy))
            if len(self._trail) > self.MAX_TRAIL:
                self._trail.pop(0)
            area_ratio = float(w * h) / self._init_area
            return {
                "ok": True, "bbox": self.bbox, "raw_bbox": self.bbox,
                "kalman_pred": None, "centre_trail": list(self._trail),
                "velocity": (0., 0., 0., 0.), "jump_event": None,
                "conf": 1.0, "area_ratio": area_ratio,
                "conf_history": [], "scale_history": [],
                "dist_history": [], "iou_history": [],
                "w_history": [], "h_history": [], "total_jumps": 0,
            }
        return {
            "ok": False, "bbox": None, "raw_bbox": None,
            "kalman_pred": None, "centre_trail": list(self._trail),
            "velocity": (0., 0., 0., 0.), "jump_event": None,
            "conf": 0., "area_ratio": 0.,
            "conf_history": [], "scale_history": [],
            "dist_history": [], "iou_history": [],
            "w_history": [], "h_history": [], "total_jumps": 0,
        }

_TARGET_FPS   = 30
_TARGET_MS    = 1000.0 / _TARGET_FPS   # 33.33 ms per frame
_MAX_TRACKERS = 4


def _empty_result() -> dict:
    return {
        "ok": False, "bbox": None, "raw_bbox": None,
        "kalman_pred": None, "centre_trail": [],
        "velocity": (0.,0.,0.,0.), "jump_event": None,
        "conf": 0., "area_ratio": 0.,
        "conf_history": [], "scale_history": [],
        "dist_history": [], "iou_history": [],
        "w_history": [], "h_history": [], "total_jumps": 0,
    }


_DET_MODEL_PATH = "/Users/gaurav/tracker_lab/yolov26nobb.pt"


def _clamp_bbox(bbox: tuple, frame: np.ndarray):
    """Clamp (x,y,w,h) to frame bounds. Returns None if result is < 8×8."""
    fh, fw = frame.shape[:2]
    x  = max(0, int(bbox[0]))
    y  = max(0, int(bbox[1]))
    x2 = min(fw, int(bbox[0]) + int(bbox[2]))
    y2 = min(fh, int(bbox[1]) + int(bbox[3]))
    w, h = x2 - x, y2 - y
    if w < 8 or h < 8:
        return None
    return (x, y, w, h)


class _DetTrack:
    """Constant-velocity Kalman track for a single detection AABB (SORT-style)."""

    def __init__(self, box: tuple):
        x, y, w, h = box
        cx, cy = x + w * 0.5, y + h * 0.5
        # State: [cx, cy, w, h, vcx, vcy, vw, vh]
        self._x = np.array([cx, cy, float(w), float(h),
                             0., 0., 0., 0.], dtype=np.float64)
        self._P = np.diag([10., 10., 10., 10., 1e4, 1e4, 1e3, 1e3])
        self._F = np.eye(8);  self._F[[0,1,2,3], [4,5,6,7]] = 1.0
        self._H = np.eye(4, 8)
        self._Q = np.diag([1., 1., 2., 2., 0.5, 0.5, 0.1, 0.1])
        self._R = np.diag([4., 4., 16., 16.])
        self.hits             = 1
        self.age              = 1
        self.time_since_update = 0

    def predict(self):
        self._x = self._F @ self._x
        self._P = self._F @ self._P @ self._F.T + self._Q
        self.age += 1
        self.time_since_update += 1

    def update(self, box: tuple):
        x, y, w, h = box
        z   = np.array([x + w * 0.5, y + h * 0.5, float(w), float(h)])
        y_r = z - self._H @ self._x
        S   = self._H @ self._P @ self._H.T + self._R
        K   = self._P @ self._H.T @ np.linalg.inv(S)
        self._x = self._x + K @ y_r
        self._P = (np.eye(8) - K @ self._H) @ self._P
        self.hits += 1
        self.time_since_update = 0

    @property
    def box(self) -> tuple:
        cx, cy, w, h = self._x[:4]
        w = max(10., float(w));  h = max(10., float(h))
        return (int(cx - w * 0.5), int(cy - h * 0.5), int(w), int(h))


class DetectionTracker:
    """
    Lightweight SORT-style tracker applied to raw OBB detection boxes.
    Outputs temporally smoothed AABB boxes used by AI Acquisition to avoid
    reinitialising trackers on single-frame detection glitches.
    """

    def __init__(self, max_age: int = 5, min_hits: int = 2,
                 iou_thr: float = 0.25):
        self._max_age  = max_age
        self._min_hits = min_hits
        self._iou_thr  = iou_thr
        self._tracks: list = []

    def reset(self):
        self._tracks.clear()

    def update(self, det_aabbs: list) -> list:
        """
        det_aabbs : list of (x,y,w,h) for this frame.
        Returns   : smoothed (x,y,w,h) boxes for confirmed, active tracks.
        """
        for t in self._tracks:
            t.predict()

        matched, unmatched_d, _ = self._match(det_aabbs)
        for di, ti in matched:
            self._tracks[ti].update(det_aabbs[di])
        for di in unmatched_d:
            self._tracks.append(_DetTrack(det_aabbs[di]))

        self._tracks = [t for t in self._tracks
                        if t.time_since_update <= self._max_age]
        return [t.box for t in self._tracks
                if t.hits >= self._min_hits and t.time_since_update == 0]

    def _match(self, dets: list):
        if not self._tracks or not dets:
            return [], list(range(len(dets))), list(range(len(self._tracks)))
        n_d, n_t = len(dets), len(self._tracks)
        iou_mat  = np.zeros((n_d, n_t))
        for di, d in enumerate(dets):
            for ti, t in enumerate(self._tracks):
                iou_mat[di, ti] = _iou_xywh(d, t.box)
        matched, used_d, used_t = [], set(), set()
        for idx in np.argsort(-iou_mat.ravel()):
            di, ti = divmod(int(idx), n_t)
            if di in used_d or ti in used_t:
                continue
            if iou_mat[di, ti] < self._iou_thr:
                break
            matched.append((di, ti))
            used_d.add(di);  used_t.add(ti)
        return (matched,
                [i for i in range(n_d) if i not in used_d],
                [i for i in range(n_t) if i not in used_t])


def _iou_xywh(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(ax, bx);  iy = max(ay, by)
    iw = min(ax+aw, bx+bw) - ix
    ih = min(ay+ah, by+bh) - iy
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / float(aw*ah + bw*bh - inter)


def _acquisition_assist(frame: np.ndarray, bbox: tuple,
                         margin: float = 0.30) -> tuple:
    """
    Refine a tracker bbox by finding the tightest axis-aligned box around
    the dominant Shi-Tomasi corner cluster inside an expanded search region.
    Falls back to the original bbox when features are insufficient.
    """
    x, y, w, h = (int(v) for v in bbox)
    fh, fw = frame.shape[:2]
    sx = max(0, int(x - w * margin))
    sy = max(0, int(y - h * margin))
    ex = min(fw, int((x + w) + w * margin))
    ey = min(fh, int((y + h) + h * margin))
    if ex - sx < 8 or ey - sy < 8:
        return bbox
    gray = cv2.cvtColor(frame[sy:ey, sx:ex], cv2.COLOR_BGR2GRAY)
    corners = cv2.goodFeaturesToTrack(gray, maxCorners=120,
                                       qualityLevel=0.01, minDistance=3)
    if corners is None or len(corners) < 6:
        return bbox
    # translate corners back to frame coordinates
    pts = corners.reshape(-1, 2) + np.array([sx, sy], dtype=np.float32)
    # keep only corners within (0.5 + margin) × original half-dimensions
    cx0, cy0 = x + w / 2.0, y + h / 2.0
    rx, ry = w * (0.5 + margin), h * (0.5 + margin)
    mask = (np.abs(pts[:, 0] - cx0) <= rx) & (np.abs(pts[:, 1] - cy0) <= ry)
    pts = pts[mask]
    if len(pts) < 4:
        return bbox
    x1 = int(pts[:, 0].min());  y1 = int(pts[:, 1].min())
    x2 = int(pts[:, 0].max());  y2 = int(pts[:, 1].max())
    rw, rh = x2 - x1, y2 - y1
    if rw < 4 or rh < 4:
        return bbox
    # Sanity check: refined centre must stay within (margin * size) of original centre
    rcx, rcy = x1 + rw / 2.0, y1 + rh / 2.0
    if abs(rcx - cx0) > rx or abs(rcy - cy0) > ry:
        return bbox
    return (max(0, x1), max(0, y1),
            min(rw, fw - x1), min(rh, fh - y1))


class VideoThread(QThread):
    # ── signals ───────────────────────────────────────────────────────────────
    frame_ready    = pyqtSignal(np.ndarray, list, list)  # (BGR frame, tracker_results, obb_polys)
    stats_updated  = pyqtSignal(dict)
    tracker_lost   = pyqtSignal(int, str)           # tracker index, reason string
    tracker_reinit = pyqtSignal(int)                # tracker index

    # ─────────────────────────────────────────────────────────────────────────
    def __init__(self, source, tracker_name: str = "csrt",
                 params: dict | None = None, parent=None):
        super().__init__(parent)
        self._source       = source
        self._tracker_name = tracker_name.lower()
        self._lock         = threading.Lock()

        # Shared state (protected by _lock)
        self._pending: dict = {}
        self._paused:  bool = False
        self._stop:    bool = False

        # Detection state (only touched in run())
        self._det_enabled:    bool  = False
        self._det_model             = None   # loaded lazily
        self._det_conf:       float = 0.25
        self._last_det_boxes: list  = []
        self._det_tracker:    DetectionTracker = DetectionTracker()
        self._stable_det_aabbs: list = []

        # Working state (only touched in run())
        self._params          = dict(params) if params else default_params()
        self._trackers:       list = []
        self._was_ok:         List[bool] = []
        self._missed_counts:  List[int]  = []
        self._loss_reasons:   List[str]  = []
        self._max_missed:     int        = 45   # ~1.5 s at 30 fps
        self._last_results:   List[dict] = []

        # Acquisition Assist (Feature 8)
        self._acq_assist:        bool  = False
        self._acq_margin:        float = 0.30

        # AI Acquisition (periodic reinit from detection box)
        self._ai_acq:            bool  = False
        self._ai_acq_interval:   int   = 30    # reinit every N frames
        self._ai_acq_iou_min:    float = 0.10  # minimum IoU to accept a detection

        # Intelligent Assist (Feature 9)
        self._intel_assist:      bool  = False
        self._ia_drift_lo:       float = 0.60
        self._ia_drift_hi:       float = 1.80
        self._ia_trigger_frames: int   = 10
        self._ia_min_interval:   int   = 30
        self._ia_drift_counts:   List[int] = []
        self._ia_last_acq:       List[int] = []
        self._current_frame:  Optional[np.ndarray] = None
        self._frame_no:       int   = 0
        self._fps_ema:        float = 0.0

    # ── public API ────────────────────────────────────────────────────────────

    def set_params(self, params: dict):
        """Update tracker params; reinits all active trackers."""
        with self._lock:
            self._pending['params'] = dict(params)

    def set_bbox(self, bbox: tuple):
        """Clear all trackers and start fresh with one bbox."""
        with self._lock:
            self._pending['clear_trackers'] = True
            self._pending.setdefault('add_trackers', [])
            self._pending['add_trackers'] = [bbox]

    def add_tracker(self, bbox: tuple):
        """Add a new tracker (up to _MAX_TRACKERS) without clearing existing ones."""
        with self._lock:
            lst = self._pending.setdefault('add_trackers', [])
            lst.append(bbox)

    def remove_tracker(self, idx: int):
        """Remove tracker at index idx (0-based)."""
        with self._lock:
            self._pending['remove_tracker'] = idx

    def nudge_tracker(self, idx: int, dx: int, dy: int):
        """Shift tracker bbox by (dx, dy) pixels and reinit on the current frame."""
        with self._lock:
            self._pending.setdefault('nudges', []).append((idx, dx, dy))

    def set_max_missed(self, n: int):
        with self._lock:
            self._pending['max_missed'] = int(n)

    def enable_acq_assist(self, enabled: bool, margin: float = 0.30):
        with self._lock:
            self._pending['acq_assist'] = (bool(enabled), float(margin))

    def enable_intel_assist(self, enabled: bool):
        with self._lock:
            self._pending['intel_assist'] = bool(enabled)

    def set_ia_drift(self, lo: float, hi: float):
        with self._lock:
            self._pending['ia_drift'] = (float(lo), float(hi))

    def set_ia_trigger(self, frames: int):
        with self._lock:
            self._pending['ia_trigger'] = int(frames)

    def set_ia_interval(self, frames: int):
        with self._lock:
            self._pending['ia_interval'] = int(frames)

    def enable_ai_acq(self, enabled: bool, interval: int = 30,
                      iou_min: float = 0.10):
        with self._lock:
            self._pending['ai_acq'] = (bool(enabled), int(interval),
                                       float(iou_min))

    def enable_detection(self, enabled: bool):
        with self._lock:
            self._pending['det_enabled'] = enabled

    def set_det_conf(self, conf: float):
        with self._lock:
            self._pending['det_conf'] = conf

    def set_paused(self, paused: bool):
        with self._lock:
            self._paused = paused

    def step(self, direction: int = 1):
        with self._lock:
            self._pending['step'] = direction

    def seek(self, frame_no: int):
        with self._lock:
            self._pending['seek'] = frame_no

    def request_stop(self):
        with self._lock:
            self._stop = True

    # ── internal helpers ──────────────────────────────────────────────────────

    def _load_detector(self):
        try:
            from ultralytics import YOLO
            self._det_model = YOLO(_DET_MODEL_PATH)
        except Exception as e:
            print(f"[detection] model load failed: {e}")
            self._det_enabled = False

    def _make_tracker(self):
        if self._tracker_name == "csrt":
            return CSRTWrapper()
        return _GenericTrackerWrapper(self._tracker_name)

    def _drain_pending(self, cap):
        with self._lock:
            pending = dict(self._pending)
            self._pending.clear()

        if 'params' in pending:
            self._params = pending['params']
            # Reinit every active tracker on the current frame
            for i, t in enumerate(self._trackers):
                if self._current_frame is not None and t.bbox is not None:
                    t.init(self._current_frame, t.bbox, self._params)
                    self.tracker_reinit.emit(i)

        if 'clear_trackers' in pending:
            self._trackers.clear()
            self._was_ok.clear()
            self._missed_counts.clear()
            self._loss_reasons.clear()
            self._ia_drift_counts.clear()
            self._ia_last_acq.clear()
            self._last_results.clear()

        for bbox in pending.get('add_trackers', []):
            if len(self._trackers) >= _MAX_TRACKERS:
                break
            if self._current_frame is not None:
                if self._acq_assist:
                    bbox = _acquisition_assist(self._current_frame, bbox,
                                               self._acq_margin)
                bbox = _clamp_bbox(bbox, self._current_frame)
                if bbox is None:
                    continue
                t = self._make_tracker()
                t.init(self._current_frame, bbox, self._params)
                self._trackers.append(t)
                self._was_ok.append(True)
                self._missed_counts.append(0)
                self._loss_reasons.append("")
                self._ia_drift_counts.append(0)
                self._ia_last_acq.append(0)
                self._last_results.append(_empty_result())
                self.tracker_reinit.emit(len(self._trackers) - 1)

        if 'remove_tracker' in pending:
            idx = pending['remove_tracker']
            if 0 <= idx < len(self._trackers):
                del self._trackers[idx]
                del self._was_ok[idx]
                del self._missed_counts[idx]
                del self._loss_reasons[idx]
                del self._ia_drift_counts[idx]
                del self._ia_last_acq[idx]
                del self._last_results[idx]

        for idx, dx, dy in pending.get('nudges', []):
            if 0 <= idx < len(self._trackers):
                t = self._trackers[idx]
                if t.bbox is not None and self._current_frame is not None:
                    x, y, w, h = t.bbox
                    fh, fw = self._current_frame.shape[:2]
                    nx = max(0, min(x + dx, fw - w))
                    ny = max(0, min(y + dy, fh - h))
                    safe = _clamp_bbox((nx, ny, w, h), self._current_frame)
                    if safe is None:
                        continue
                    t.init(self._current_frame, safe, self._params)
                    self._missed_counts[idx] = 0
                    self._ia_drift_counts[idx] = 0
                    self._ia_last_acq[idx] = self._frame_no
                    self.tracker_reinit.emit(idx)

        if 'max_missed' in pending:
            self._max_missed = int(pending['max_missed'])

        if 'acq_assist' in pending:
            self._acq_assist, self._acq_margin = pending['acq_assist']

        if 'intel_assist' in pending:
            self._intel_assist = bool(pending['intel_assist'])

        if 'ia_drift' in pending:
            self._ia_drift_lo, self._ia_drift_hi = pending['ia_drift']

        if 'ia_trigger' in pending:
            self._ia_trigger_frames = int(pending['ia_trigger'])

        if 'ia_interval' in pending:
            self._ia_min_interval = int(pending['ia_interval'])

        if 'ai_acq' in pending:
            self._ai_acq, self._ai_acq_interval, self._ai_acq_iou_min = (
                pending['ai_acq'])

        if 'det_conf' in pending:
            self._det_conf = float(pending['det_conf'])

        if 'det_enabled' in pending:
            self._det_enabled = bool(pending['det_enabled'])
            if self._det_enabled and self._det_model is None:
                self._load_detector()
            if not self._det_enabled:
                self._last_det_boxes   = []
                self._stable_det_aabbs = []
                self._det_tracker.reset()

        if 'seek' in pending and self._is_file(cap):
            cap.set(cv2.CAP_PROP_POS_FRAMES, pending['seek'])
            ret, frame = cap.read()
            if ret:
                self._current_frame = frame
                self._frame_no = pending['seek']

        if 'step' in pending:
            direction = pending['step']
            if direction > 0:
                ret, frame = cap.read()
                if ret:
                    self._current_frame = frame
                    self._frame_no += 1
            else:
                target = max(0, self._frame_no - 2)
                if self._is_file(cap):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ret, frame = cap.read()
                    if ret:
                        self._current_frame = frame
                        self._frame_no = target

    @staticmethod
    def _is_file(cap) -> bool:
        return cap.get(cv2.CAP_PROP_FRAME_COUNT) > 1

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cap = cv2.VideoCapture(self._source)
        if not cap.isOpened():
            return

        while True:
            frame_start = time.perf_counter()

            with self._lock:
                stop   = self._stop
                paused = self._paused
            if stop:
                break

            self._drain_pending(cap)

            # ── advance frame ────────────────────────────────────────────────
            new_frame = False
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    if self._is_file(cap):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self._frame_no = 0
                        ret, frame = cap.read()
                    if not ret:
                        self.msleep(16)
                        continue
                self._current_frame = frame
                self._frame_no += 1
                new_frame = True

            if self._current_frame is None:
                self.msleep(16)
                continue

            # ── run all trackers ─────────────────────────────────────────────
            total_track_ms = 0.0
            _to_remove: list = []
            if new_frame and self._trackers:
                for i, t in enumerate(self._trackers):
                    t0 = time.perf_counter()
                    result = t.update(self._current_frame, self._frame_no)
                    total_track_ms += (time.perf_counter() - t0) * 1000.0

                    if result["ok"]:
                        self._missed_counts[i] = 0
                    else:
                        self._missed_counts[i] += 1
                        # On the first miss, diagnose the likely cause
                        if self._missed_counts[i] == 1:
                            hist = result.get("conf_history", [])
                            good = [v for v in hist if v > 0]
                            last_conf = good[-1] if good else 0.
                            self._loss_reasons[i] = (
                                f"CSRT peak response lost  (last conf {last_conf:.2f})"
                            )

                    # Emit tracker_lost exactly once when coasting window expires
                    if self._missed_counts[i] == self._max_missed:
                        self.tracker_lost.emit(i, self._loss_reasons[i])

                    coasting = (not result["ok"] and
                                self._missed_counts[i] < self._max_missed)
                    result = dict(result)
                    result['coasting']      = coasting
                    result['missed_frames'] = self._missed_counts[i]

                    # ── Jump detected → erase this tracker ───────────────────
                    jump_ev = result.get("jump_event")
                    if jump_ev is not None and getattr(jump_ev, "is_jump", False):
                        p = self._params
                        conds = []
                        if jump_ev.dist_ratio > p.get("dist_thresh", 0.35):
                            conds.append(
                                f"dist={jump_ev.dist_ratio:.2f}>{p.get('dist_thresh',0.35):.2f}")
                        st = p.get("size_thresh", 1.5)
                        if jump_ev.area_ratio > st:
                            conds.append(f"grew {jump_ev.area_ratio:.1f}×>{st:.1f}")
                        elif jump_ev.area_ratio < 1.0 / st:
                            conds.append(
                                f"shrunk {jump_ev.area_ratio:.2f}×<{1./st:.2f}")
                        if jump_ev.iou < p.get("iou_thresh", 0.35):
                            conds.append(
                                f"IoU={jump_ev.iou:.2f}<{p.get('iou_thresh',0.35):.2f}")
                        jump_reason = "Jump — " + (", ".join(conds) if conds else "unknown")
                        result['ok'] = False
                        self._last_results[i] = result
                        self.tracker_lost.emit(i, jump_reason)
                        _to_remove.append(i)
                        continue

                    # Intelligent Assist (Feature 9):
                    # re-acquire when area_ratio drifts outside expected range
                    if (self._intel_assist and result.get('ok') and
                            self._current_frame is not None and t.bbox is not None):
                        area_ratio = result.get('area_ratio', 1.0)
                        if (area_ratio < self._ia_drift_lo or
                                area_ratio > self._ia_drift_hi):
                            self._ia_drift_counts[i] += 1
                        else:
                            self._ia_drift_counts[i] = 0
                        since_last = self._frame_no - self._ia_last_acq[i]
                        if (self._ia_drift_counts[i] >= self._ia_trigger_frames and
                                since_last >= self._ia_min_interval):
                            new_bbox = _acquisition_assist(
                                self._current_frame, t.bbox, self._acq_margin)
                            safe = _clamp_bbox(new_bbox, self._current_frame)
                            if safe is not None and safe != t.bbox:
                                t.init(self._current_frame, safe, self._params)
                                self._ia_drift_counts[i] = 0
                                self._ia_last_acq[i] = self._frame_no
                                self.tracker_reinit.emit(i)

                    self._was_ok[i] = result["ok"]
                    self._last_results[i] = result

                # Remove jumped trackers (reverse order preserves lower indices)
                for idx in sorted(_to_remove, reverse=True):
                    del self._trackers[idx]
                    del self._was_ok[idx]
                    del self._missed_counts[idx]
                    del self._loss_reasons[idx]
                    del self._last_results[idx]
                    if idx < len(self._ia_drift_counts):
                        del self._ia_drift_counts[idx]
                        del self._ia_last_acq[idx]

            # ── run OBB detection ────────────────────────────────────────────
            if new_frame and self._det_enabled and self._det_model is not None:
                try:
                    det_results = self._det_model.predict(
                        self._current_frame,
                        conf=self._det_conf,
                        device='mps',
                        verbose=False,
                    )
                    obb = det_results[0].obb if det_results else None
                    if obb is not None and obb.xyxyxyxy is not None and len(obb.xyxyxyxy):
                        self._last_det_boxes = (
                            obb.xyxyxyxy.cpu().numpy().astype(np.int32).tolist()
                        )
                    else:
                        self._last_det_boxes = []
                except Exception:
                    self._last_det_boxes = []

            # ── Kalman-filter detection boxes → stable AABBs ─────────────────
            if new_frame and self._det_enabled:
                aabbs = []
                for poly in self._last_det_boxes:
                    pts_arr = np.array(poly, dtype=np.int32)
                    db = cv2.boundingRect(pts_arr)
                    if db[2] > 4 and db[3] > 4:
                        aabbs.append(db)
                self._stable_det_aabbs = self._det_tracker.update(aabbs)

            # ── AI Acquisition: periodic reinit from detection box ───────────
            if (new_frame and self._ai_acq and self._stable_det_aabbs and
                    self._trackers and self._current_frame is not None and
                    self._frame_no % self._ai_acq_interval == 0):
                for i, t in enumerate(self._trackers):
                    if t.bbox is None:
                        continue
                    best_iou  = 0.0
                    best_box  = None
                    for db in self._stable_det_aabbs:   # already (x,y,w,h)
                        iou = _iou_xywh(t.bbox, db)
                        if iou > best_iou:
                            best_iou = iou
                            best_box = db
                    safe_box = _clamp_bbox(best_box, self._current_frame) if best_box else None
                    if safe_box is not None and best_iou >= self._ai_acq_iou_min:
                        t.init(self._current_frame, safe_box, self._params)
                        self._missed_counts[i] = 0
                        if i < len(self._ia_drift_counts):
                            self._ia_drift_counts[i] = 0
                            self._ia_last_acq[i] = self._frame_no
                        # update last_results so the emitted frame shows new bbox
                        upd = dict(self._last_results[i])
                        upd['bbox']       = best_box
                        upd['ai_assist']  = True
                        self._last_results[i] = upd

            # ── FPS accounting ───────────────────────────────────────────────
            elapsed_ms = (time.perf_counter() - frame_start) * 1000.0
            inst_fps   = 1000.0 / max(elapsed_ms, 1.0)
            self._fps_ema = (0.85*self._fps_ema + 0.15*inst_fps
                             if self._fps_ema else inst_fps)

            # ── emit signals ─────────────────────────────────────────────────
            self.frame_ready.emit(self._current_frame.copy(),
                                  list(self._last_results),
                                  list(self._last_det_boxes))
            self.stats_updated.emit({
                "fps":            self._fps_ema,
                "track_ms":       total_track_ms,
                "frame_no":       self._frame_no,
                "total_frames":   int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "tracker_count":  len(self._trackers),
            })

            # ── FPS cap: sleep for the remainder of the target frame time ────
            used_ms  = (time.perf_counter() - frame_start) * 1000.0
            sleep_ms = int(_TARGET_MS - used_ms)
            if paused:
                self.msleep(30)
            elif sleep_ms > 1:
                self.msleep(sleep_ms)

        cap.release()
