"""
tracker_core.py  —  CSRT tracking logic, SORT Kalman predictor, jump detector.
Drawing-free; every method returns plain data.
"""
import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple, List


# ── helpers ──────────────────────────────────────────────────────────────────

def _clamp_bbox(bbox: tuple, fw: int, fh: int) -> tuple:
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    x = max(0, min(x, fw - 1));  y = max(0, min(y, fh - 1))
    w = max(1, min(w, fw - x));  h = max(1, min(h, fh - y))
    return (x, y, w, h)


def _iou(a: tuple, b: tuple) -> float:
    ax, ay, aw, ah = a;  bx, by, bw, bh = b
    ix = max(0, min(ax+aw, bx+bw) - max(ax, bx))
    iy = max(0, min(ay+ah, by+bh) - max(ay, by))
    inter = ix * iy
    union = aw*ah + bw*bh - inter
    return inter / union if union > 0 else 0.0


# ── SORT Kalman predictor ─────────────────────────────────────────────────────

class SORTKalman:
    """
    SORT-style Kalman filter (Bewley et al. 2016).
    State: [cx, cy, s, r, vx, vy, vs]  —  s=area, r=aspect ratio.
    """

    def __init__(self, process_noise: float = 1e-2, measure_noise: float = 1e-1):
        self._ready = False
        kf = cv2.KalmanFilter(7, 4)

        F = np.eye(7, dtype=np.float32)
        F[0,4] = F[1,5] = F[2,6] = 1.0
        kf.transitionMatrix = F

        H = np.zeros((4, 7), dtype=np.float32)
        H[0,0] = H[1,1] = H[2,2] = H[3,3] = 1.0
        kf.measurementMatrix = H

        Q = np.eye(7, dtype=np.float32) * process_noise
        Q[4,4] = Q[5,5] = Q[6,6] = process_noise * 10
        kf.processNoiseCov = Q

        R = np.eye(4, dtype=np.float32) * measure_noise
        R[2,2] = R[3,3] = measure_noise * 10
        kf.measurementNoiseCov = R

        P = np.eye(7, dtype=np.float32)
        P[4,4] = P[5,5] = P[6,6] = 1000.0
        kf.errorCovPost = P
        self._kf = kf

    @staticmethod
    def _to_z(bbox: tuple) -> np.ndarray:
        x, y, w, h = bbox
        w, h = max(1., float(w)), max(1., float(h))
        return np.array([[x+w/2],[y+h/2],[w*h],[w/h]], dtype=np.float32)

    @staticmethod
    def _from_s(s: np.ndarray) -> tuple:
        cx, cy = float(s[0,0]), float(s[1,0])
        area = max(1., float(s[2,0]));  ratio = max(0.1, float(s[3,0]))
        w = max(4., float(np.sqrt(area * ratio)))
        h = max(4., float(np.sqrt(area / ratio)))
        return (cx - w/2, cy - h/2, w, h)

    def init(self, bbox: tuple) -> None:
        z = self._to_z(bbox)
        s = np.zeros((7,1), dtype=np.float32)
        s[0:4] = z
        self._kf.statePost = s
        self._ready = True

    def predict(self) -> Optional[tuple]:
        if not self._ready: return None
        if self._kf.statePost[2,0] <= 0: self._kf.statePost[2,0] = 1.0
        return self._from_s(self._kf.predict())

    def correct(self, bbox: tuple) -> tuple:
        return self._from_s(self._kf.correct(self._to_z(bbox)))

    @property
    def velocity(self) -> tuple:
        if not self._ready: return (0., 0., 0., 0.)
        s = self._kf.statePost
        return (float(s[4,0]), float(s[5,0]), float(s[6,0]), 0.)

    def predict_n(self, n: int) -> List[tuple]:
        if not self._ready: return []
        s = self._kf.statePost
        cx,cy,sc,r = float(s[0,0]),float(s[1,0]),float(s[2,0]),float(s[3,0])
        vx,vy,vs = float(s[4,0]),float(s[5,0]),float(s[6,0])
        r = max(0.1, r);  vs = max(vs, -sc*0.05)
        out = []
        for k in range(1, n+1):
            sk = max(sc*0.25, sc + k*vs)
            w = max(4., float(np.sqrt(sk*r)))
            h = max(4., float(np.sqrt(sk/r)))
            out.append((cx+k*vx - w/2, cy+k*vy - h/2, w, h))
        return out


# ── Jump detector ─────────────────────────────────────────────────────────────

@dataclass
class JumpEvent:
    frame_no:   int
    dist_ratio: float
    area_ratio: float
    iou:        float
    is_jump:    bool


class JumpDetector:
    def __init__(self, dist_thresh=0.35, size_thresh=1.5, iou_thresh=0.35, history=150):
        self.dist_thresh = dist_thresh
        self.size_thresh = size_thresh
        self.iou_thresh  = iou_thresh
        self._hist = history
        self.dist_history: List[float] = []
        self.iou_history:  List[float] = []
        self.events:       List[JumpEvent] = []
        self.total_jumps   = 0
        self._prev: Optional[tuple] = None
        self._prev2: Optional[tuple] = None
        self._n = 0

    def reset(self):
        self.dist_history.clear(); self.iou_history.clear()
        self.events.clear(); self.total_jumps = 0
        self._prev = self._prev2 = None; self._n = 0

    def _linear_pred(self) -> Optional[tuple]:
        if self._prev is None or self._prev2 is None: return self._prev
        x1,y1,w1,h1 = self._prev2;  x2,y2,w2,h2 = self._prev
        return (x2+(x2-x1), y2+(y2-y1), max(4,w2+(w2-w1)), max(4,h2+(h2-h1)))

    def check(self, bbox: tuple, sort_pred: Optional[tuple], frame_no: int) -> JumpEvent:
        pred = sort_pred if sort_pred is not None else self._linear_pred()
        if pred is None:
            self._prev2, self._prev = self._prev, bbox
            self._push(0., 1.); self._n += 1
            return JumpEvent(frame_no, 0., 1., 1., False)

        px,py,pw,ph = pred;  cx,cy,cw,ch = bbox
        diag = max(1., (pw**2+ph**2)**0.5)
        dist = ((cx+cw/2-px-pw/2)**2 + (cy+ch/2-py-ph/2)**2)**0.5 / diag
        area_ratio = max(1.,cw*ch) / max(1.,pw*ph)
        iou = _iou((int(cx),int(cy),int(cw),int(ch)), (int(px),int(py),int(pw),int(ph)))

        is_jump = (self._n >= 5) and (
            dist  > self.dist_thresh or
            area_ratio > self.size_thresh or area_ratio < 1./self.size_thresh or
            iou   < self.iou_thresh
        )
        ev = JumpEvent(frame_no, dist, area_ratio, iou, is_jump)
        if is_jump:
            self.total_jumps += 1
            self.events.append(ev)
            if len(self.events) > self._hist: self.events.pop(0)

        self._push(dist, iou)
        self._prev2, self._prev = self._prev, bbox
        self._n += 1
        return ev

    def _push(self, dist, iou):
        for lst, v in [(self.dist_history, dist), (self.iou_history, iou)]:
            lst.append(v)
            if len(lst) > self._hist: lst.pop(0)


# ── CSRT wrapper ──────────────────────────────────────────────────────────────

class CSRTWrapper:
    """
    Wraps cv2.TrackerCSRT with config-driven init, NCC confidence,
    history tracking, SORT Kalman, and jump detection.
    All methods return plain data dicts — no drawing.
    """
    TMPL_SIZE = 96
    MAX_HIST  = 150

    _BOOL_KEYS = frozenset({
        "use_hog","use_color_names","use_gray","use_rgb",
        "use_channel_weights","use_segmentation",
    })
    _INT_KEYS  = frozenset({
        "num_hog_channels_used","admm_iterations","number_of_scales",
        "histogram_bins","background_ratio",
    })
    _STR_KEYS  = frozenset({
        "window_function",
    })

    def __init__(self):
        self._tracker   = None
        self.bbox:       Optional[tuple] = None
        self._template:  Optional[np.ndarray] = None
        self._init_area: float = 1.0
        self._kalman:    Optional[SORTKalman] = None
        self.jump        = JumpDetector()

        self.conf_history:  List[float] = []
        self.scale_history: List[float] = []
        self.w_history:     List[int]   = []
        self.h_history:     List[int]   = []
        self.centre_trail:  List[tuple] = []
        self.kalman_pred:   Optional[tuple] = None
        self.last_jump:     Optional[JumpEvent] = None

    # ------------------------------------------------------------------
    def init(self, frame: np.ndarray, bbox: tuple, params: dict) -> None:
        self.bbox = bbox
        x, y, w, h = bbox
        self._init_area = float(max(1, w * h))

        # Build OpenCV params object
        p = cv2.TrackerCSRT_Params()
        for k, v in params.items():
            if not hasattr(p, k): continue
            if   k in self._BOOL_KEYS: setattr(p, k, bool(v))
            elif k in self._INT_KEYS:  setattr(p, k, int(v))
            elif k in self._STR_KEYS:  setattr(p, k, str(v))
            elif hasattr(p, k):        setattr(p, k, float(v))

        self._tracker = cv2.TrackerCSRT_create(p)
        self._tracker.init(frame, bbox)

        # Template for NCC
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        crop = gray[y:y+h, x:x+w]
        self._template = cv2.resize(crop.astype(np.float32),
                                    (self.TMPL_SIZE, self.TMPL_SIZE))

        # Kalman
        if params.get("kalman_enabled", False):
            self._kalman = SORTKalman(
                process_noise=params.get("kalman_process_noise", 0.01),
                measure_noise=params.get("kalman_measure_noise", 0.1),
            )
            self._kalman.init(bbox)
        else:
            self._kalman = None

        # Jump detector thresholds from params
        self.jump = JumpDetector(
            dist_thresh=params.get("dist_thresh", 0.35),
            size_thresh=params.get("size_thresh", 1.50),
            iou_thresh =params.get("iou_thresh",  0.35),
        )

        # Reset histories
        for lst in (self.conf_history, self.scale_history,
                    self.w_history, self.h_history, self.centre_trail):
            lst.clear()
        self.kalman_pred = None
        self.last_jump   = None

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray, frame_no: int = 0) -> dict:
        """Run one tracking step. Returns a result dict."""
        if self._tracker is None or self.bbox is None:
            return self._empty_result(frame_no)

        fh, fw = frame.shape[:2]

        if self._kalman is not None:
            self.kalman_pred = self._kalman.predict()

        ok, box = self._tracker.update(frame)

        if ok:
            raw  = _clamp_bbox((int(box[0]),int(box[1]),int(box[2]),int(box[3])), fw, fh)
            self.last_jump = self.jump.check(raw, self.kalman_pred, frame_no)

            if self._kalman is not None:
                kx, ky, kw, kh = self._kalman.correct(raw)
                bbox = _clamp_bbox((int(round(kx)),int(round(ky)),
                                    int(round(kw)),int(round(kh))), fw, fh)
            else:
                bbox = raw

            self.bbox = bbox
            cx, cy = bbox[0]+bbox[2]//2, bbox[1]+bbox[3]//2
            self.centre_trail.append((cx, cy))
            if len(self.centre_trail) > 40: self.centre_trail.pop(0)

            conf       = self._ncc(frame, bbox)
            area_ratio = float(bbox[2]*bbox[3]) / self._init_area
            velocity   = self._kalman.velocity if self._kalman else (0.,0.,0.,0.)
            self._push(conf, area_ratio, bbox[2], bbox[3])

            return {
                "ok": True, "bbox": bbox, "raw_bbox": raw,
                "kalman_pred": self.kalman_pred,
                "centre_trail": list(self.centre_trail),
                "velocity": velocity,
                "jump_event": self.last_jump,
                "conf": conf, "area_ratio": area_ratio,
                **self._histories(),
            }
        else:
            last_ar = float(self.bbox[2]*self.bbox[3])/self._init_area if self.bbox else 0.
            self._push(0., last_ar, 0, 0)
            return {
                "ok": False, "bbox": None, "raw_bbox": None,
                "kalman_pred": self.kalman_pred,
                "centre_trail": list(self.centre_trail),
                "velocity": (0.,0.,0.,0.),
                "jump_event": None, "conf": 0., "area_ratio": last_ar,
                **self._histories(),
            }

    # ------------------------------------------------------------------
    def _empty_result(self, frame_no: int) -> dict:
        return {
            "ok": False, "bbox": None, "raw_bbox": None,
            "kalman_pred": None, "centre_trail": [],
            "velocity": (0.,0.,0.,0.), "jump_event": None,
            "conf": 0., "area_ratio": 0., **self._histories(),
        }

    def _ncc(self, frame: np.ndarray, bbox: tuple) -> float:
        if self._template is None: return 0.
        x, y, w, h = bbox
        fh, fw = frame.shape[:2]
        x2, y2 = min(fw, x+w), min(fh, y+h)
        if x2 <= x or y2 <= y: return 0.
        gray = cv2.cvtColor(frame[y:y2, x:x2], cv2.COLOR_BGR2GRAY).astype(np.float32)
        r    = cv2.resize(gray, (self.TMPL_SIZE, self.TMPL_SIZE))
        t, r = self._template - self._template.mean(), r - r.mean()
        ts, rs = t.std(), r.std()
        if ts < 1e-6 or rs < 1e-6: return 0.
        return float(np.clip((np.mean((t/ts)*(r/rs)) + 1.) / 2., 0., 1.))

    def _push(self, conf, scale, w, h):
        for lst, v in [(self.conf_history,  conf),
                       (self.scale_history, scale),
                       (self.w_history, w),
                       (self.h_history, h)]:
            lst.append(v)
            if len(lst) > self.MAX_HIST: lst.pop(0)

    def _histories(self) -> dict:
        return {
            "conf_history":  list(self.conf_history),
            "scale_history": list(self.scale_history),
            "dist_history":  list(self.jump.dist_history),
            "iou_history":   list(self.jump.iou_history),
            "w_history":     list(self.w_history),
            "h_history":     list(self.h_history),
            "total_jumps":   self.jump.total_jumps,
        }
