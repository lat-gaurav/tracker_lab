"""
drawing.py  —  All annotation drawing on OpenCV frames.
Each function checks the `annotations` dict before drawing.
"""
import cv2
import numpy as np
from typing import Optional

_FONT    = cv2.FONT_HERSHEY_SIMPLEX
_DET_COLOR = (0, 220, 255)   # bright yellow — distinct from tracker colors

_DET_ARM_FRAC = 0.25   # corner bracket arm = 25 % of the shorter adjacent edge


def _draw_obb_corners(frame: np.ndarray, pts: np.ndarray) -> None:
    """Draw corner-bracket L-marks at each vertex of an OBB quad."""
    n = len(pts)
    for i in range(n):
        p     = pts[i].astype(float)
        prev_ = pts[(i - 1) % n].astype(float)
        next_ = pts[(i + 1) % n].astype(float)
        # arm length = fraction of the shorter adjacent edge
        e1 = np.linalg.norm(next_ - p)
        e2 = np.linalg.norm(prev_ - p)
        arm = _DET_ARM_FRAC * min(e1, e2)
        d1 = (next_ - p) / (e1 or 1) * arm
        d2 = (prev_ - p) / (e2 or 1) * arm
        pi = tuple(p.astype(int))
        cv2.line(frame, pi, tuple((p + d1).astype(int)), _DET_COLOR, 1, cv2.LINE_AA)
        cv2.line(frame, pi, tuple((p + d2).astype(int)), _DET_COLOR, 1, cv2.LINE_AA)


def draw_detections(frame: np.ndarray, obb_polys: list,
                    max_dets: int = 10, corners_only: bool = True) -> None:
    """Draw OBB detections in-place.

    max_dets     — show only the first N polygons (sorted by model confidence,
                   i.e. order already returned by YOLO)
    corners_only — True → corner-bracket marks; False → full outline polygon
    """
    for poly in obb_polys[:max_dets]:
        pts = np.array(poly, dtype=np.int32)
        if corners_only:
            _draw_obb_corners(frame, pts)
        else:
            cv2.polylines(frame, [pts.reshape(-1, 1, 2)],
                          isClosed=True, color=_DET_COLOR, thickness=1)

# BGR colors for up to 4 simultaneous trackers
_TRACKER_COLORS = [
    (0,  230,  80),   # green
    (255, 180,  0),   # cyan-blue
    (0,  140, 255),   # orange
    (255,  0, 200),   # purple-pink
]


def apply_annotations(frame: np.ndarray, result: dict, annotations: dict) -> np.ndarray:
    """Draw annotations for a single tracker (backward-compatible)."""
    return apply_annotations_multi(frame, [result], annotations)


def apply_annotations_multi(frame: np.ndarray, results: list, annotations: dict) -> np.ndarray:
    """
    Draw annotations for all active trackers.

    results : list of result dicts from CSRTWrapper.update()
    """
    vis = frame.copy()
    for i, result in enumerate(results):
        color = _TRACKER_COLORS[i % len(_TRACKER_COLORS)]
        label = f"T{i+1}"

        if result.get("ok"):
            bbox = result["bbox"]
            if annotations.get("bbox", True):
                _draw_bbox(vis, bbox, result.get("conf", 1.0), color, label,
                           ai_assist=result.get("ai_assist", False))
            if annotations.get("conf_bar", True):
                _draw_conf_bar(vis, result.get("conf", 0.0), bbox, color)

        if annotations.get("trail", True):
            _draw_trail(vis, result.get("centre_trail", []), color)

        if annotations.get("velocity", True) and result.get("ok"):
            _draw_velocity(vis, result.get("centre_trail", []), result.get("velocity", (0,0,0,0)), color)

        if annotations.get("kalman", True):
            _draw_kalman(vis, result.get("kalman_pred"), result.get("ok", False), color)

        # Coasting label (shown when tracker is searching after losing target)
        if result.get("coasting") and annotations.get("kalman", True):
            _draw_coasting(vis, result.get("kalman_pred"), label, color)

        if annotations.get("jump_overlay", True):
            _draw_jump(vis, result.get("jump_event"))

    return vis


# ── individual annotation functions ──────────────────────────────────────────

def _draw_bbox(frame: np.ndarray, bbox: tuple, conf: float,
               base_color: tuple = (0, 230, 80), label: str = "CSRT",
               ai_assist: bool = False):
    x, y, w, h = (int(v) for v in bbox)
    # Fade base color toward gray with low confidence
    b0, g0, r0 = base_color
    color = (int(b0 * conf + 40*(1-conf)),
             int(g0 * conf + 40*(1-conf)),
             int(r0 * conf + 40*(1-conf)))

    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 1)

    # Corner brackets
    arm = min(w, h) // 5
    for px, py, sx, sy in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
        cv2.line(frame, (px, py), (px+sx*arm, py), color, 1)
        cv2.line(frame, (px, py), (px, py+sy*arm), color, 1)

    if ai_assist:
        _draw_ai_triangle(frame, (x, y, w, h), base_color)


def _draw_conf_bar(frame: np.ndarray, conf: float, bbox: tuple,
                   base_color: tuple = (0, 230, 80)):
    """Thin confidence bar just below the bounding box."""
    x, y, w, h = (int(v) for v in bbox)
    fh, fw = frame.shape[:2]
    bar_y = min(fh - 4, y + h + 2)
    bar_w = int(w * conf)
    b0, g0, r0 = base_color
    color = (int(b0*conf), int(g0*conf), int(r0*conf))
    cv2.rectangle(frame, (x, bar_y), (x+w, bar_y+3), (30,30,30), -1)
    if bar_w > 0:
        cv2.rectangle(frame, (x, bar_y), (x+bar_w, bar_y+3), color, -1)


def _draw_trail(frame: np.ndarray, trail: list, base_color: tuple = (80, 200, 255)):
    if len(trail) < 2:
        return
    b0, g0, r0 = base_color
    for i in range(1, len(trail)):
        alpha = i / len(trail)
        col = (int(b0*alpha), int(g0*alpha), int(r0*alpha))
        cv2.line(frame, trail[i-1], trail[i], col, 1, cv2.LINE_AA)


def _draw_velocity(frame: np.ndarray, trail: list, velocity: tuple,
                   base_color: tuple = (0, 255, 200)):
    if not trail:
        return
    vx, vy = velocity[0], velocity[1]
    speed = (vx**2 + vy**2) ** 0.5
    if speed < 0.5:
        return
    cx, cy = trail[-1]
    scale = 4.0
    ex, ey = int(cx + vx*scale), int(cy + vy*scale)
    cv2.arrowedLine(frame, (cx, cy), (ex, ey), base_color, 1,
                    cv2.LINE_AA, tipLength=0.3)
    cv2.putText(frame, f"{speed:.1f}px/f", (cx+6, cy-6),
                _FONT, 0.38, base_color, 1, cv2.LINE_AA)


def _draw_ai_triangle(frame: np.ndarray, bbox: tuple, color: tuple) -> None:
    """Downward-pointing filled triangle above the bbox top edge (AI assist indicator)."""
    x, y, w, _ = (int(v) for v in bbox)
    cx = x + w // 2
    size = 8
    pts = np.array([[cx, y - 2],
                    [cx - size, y - size - 2],
                    [cx + size, y - size - 2]], np.int32)
    cv2.fillPoly(frame, [pts], color)
    cv2.polylines(frame, [pts], isClosed=True, color=(255, 255, 255), thickness=1)


def _draw_coasting(frame: np.ndarray, pred: Optional[tuple],
                   label: str, color: tuple) -> None:
    """'<label> COASTING' text anchored at the Kalman predicted top-left."""
    if pred is None:
        return
    px, py = int(round(pred[0])), int(round(pred[1]))
    txt = f"{label} COASTING"
    (tw, th), _ = cv2.getTextSize(txt, _FONT, 0.38, 1)
    cv2.rectangle(frame, (px, py - th - 6), (px + tw + 4, py - 2), (30, 30, 30), -1)
    cv2.putText(frame, txt, (px + 2, py - 4), _FONT, 0.38, color, 1, cv2.LINE_AA)


def _draw_kalman(frame: np.ndarray, pred: Optional[tuple], tracker_ok: bool,
                 base_color: tuple = (255, 200, 0)):
    if pred is None:
        return
    px, py, pw, ph = (int(round(v)) for v in pred)
    col = base_color if tracker_ok else tuple(int(c * 0.6) for c in base_color)
    cv2.rectangle(frame, (px, py), (px+pw, py+ph), col, 1)
    lbl = "K" if tracker_ok else "K-ghost"
    cv2.putText(frame, lbl, (px+2, py-4), _FONT, 0.38, col, 1, cv2.LINE_AA)


def _draw_jump(frame: np.ndarray, event):
    if event is None or not event.is_jump:
        return
    fh, fw = frame.shape[:2]
    cv2.rectangle(frame, (2, 2), (fw-2, fh-2), (0, 0, 220), 1)
    msg = f"JUMP  dist={event.dist_ratio:.2f}  area={event.area_ratio:.2f}x  iou={event.iou:.2f}"
    (tw, th), _ = cv2.getTextSize(msg, _FONT, 0.48, 1)
    cv2.rectangle(frame, (4, fh-th-14), (4+tw+6, fh-4), (0, 0, 160), -1)
    cv2.putText(frame, msg, (7, fh-8), _FONT, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
