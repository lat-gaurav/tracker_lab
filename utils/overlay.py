import cv2
import numpy as np

# Per-tracker colour palette (BGR)
COLORS = [
    (0, 220, 0),       # green   – tracker 0
    (0, 140, 255),     # orange  – tracker 1
    (220, 0, 220),     # magenta – tracker 2
    (0, 220, 220),     # yellow  – tracker 3
]

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_BAR_H = 28   # top HUD bar height
_HELP_H = 22  # bottom help bar height


# ---------------------------------------------------------------------------
# Bounding box
# ---------------------------------------------------------------------------

def draw_bbox(frame: np.ndarray, bbox: tuple, color: tuple, label: str = "") -> None:
    """Draw a labelled bounding box on *frame* in-place."""
    x, y, w, h = (int(v) for v in bbox)
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

    if label:
        (tw, th), baseline = cv2.getTextSize(label, _FONT, 0.55, 1)
        by = max(y - 4, th + 4)
        # filled label background
        cv2.rectangle(frame, (x, by - th - baseline - 2), (x + tw + 6, by + 2), color, -1)
        luma = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
        txt_color = (0, 0, 0) if luma > 128 else (255, 255, 255)
        cv2.putText(frame, label, (x + 3, by - baseline), _FONT, 0.55, txt_color, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Top HUD bar
# ---------------------------------------------------------------------------

def draw_hud(
    frame: np.ndarray,
    tracker_name: str,
    frame_idx: int,
    fps: float,
    paused: bool,
    ok: bool,
    track_ms: float = 0.0,
) -> None:
    h, w = frame.shape[:2]

    # semi-transparent dark bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, _BAR_H), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # status
    if paused:
        status, s_color = "PAUSED", (0, 220, 220)
    elif ok:
        status, s_color = "TRACKING", (0, 220, 0)
    else:
        status, s_color = "LOST", (0, 0, 220)

    # colour-code tracker time: green <20ms, yellow <50ms, red >=50ms
    if track_ms < 20:
        ms_color = (100, 220, 100)
    elif track_ms < 50:
        ms_color = (0, 200, 220)
    else:
        ms_color = (60, 60, 220)

    left     = f"  {tracker_name}"
    mid      = f"Frame {frame_idx}"
    fps_txt  = f"FPS {fps:5.1f}"
    ms_txt   = f"{track_ms:5.1f} ms/frame"

    cv2.putText(frame, left,    (4,  19), _FONT, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, mid,     (w // 2 - 40, 19), _FONT, 0.52, (220, 220, 220), 1, cv2.LINE_AA)

    # fps + tracker time, right-aligned before status
    (ms_w, _), _ = cv2.getTextSize(ms_txt, _FONT, 0.52, 1)
    (fps_w, _), _ = cv2.getTextSize(fps_txt, _FONT, 0.52, 1)
    (sw, _), _   = cv2.getTextSize(status,  _FONT, 0.52, 1)

    x_stat = w - sw - 6
    x_fps  = x_stat - fps_w - 18
    x_ms   = x_fps  - ms_w  - 18

    cv2.putText(frame, ms_txt,  (x_ms,  19), _FONT, 0.52, ms_color,       1, cv2.LINE_AA)
    cv2.putText(frame, fps_txt, (x_fps, 19), _FONT, 0.52, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(frame, status,  (x_stat,19), _FONT, 0.52, s_color,         1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Bottom help bar
# ---------------------------------------------------------------------------

def draw_help(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - _HELP_H), (w, h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    keys = "SPACE pause/resume   R reselect ROI   \u2190\u2192 step frame   Q quit"
    cv2.putText(frame, keys, (6, h - 6), _FONT, 0.40, (180, 180, 180), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Compare-mode divider
# ---------------------------------------------------------------------------

def draw_divider(frame: np.ndarray) -> None:
    """Draw a thin vertical line at the centre (for hstacked compare frames)."""
    h, w = frame.shape[:2]
    cx = w // 2
    cv2.line(frame, (cx, 0), (cx, h), (80, 80, 80), 1)
