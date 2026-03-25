"""
YOLO detection + ByteTrack multi-object tracker via Ultralytics.

The tracker initializes with a drawn ROI.  On the first update it locks onto
the detection whose centre is closest to the ROI centre and follows that
track ID for the rest of the sequence.  Re-select (R key) resets the lock.
"""

import numpy as np
from .base import TrackerBase

try:
    from ultralytics import YOLO as _YOLO
    _ULTRA_OK = True
except ImportError as _e:
    _ULTRA_OK = False
    _IMPORT_ERR = str(_e)


def _iou(a, b):
    """IoU between two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(ax, bx)
    iy = max(ay, by)
    ix2 = min(ax + aw, bx + bw)
    iy2 = min(ay + ah, by + bh)
    inter = max(0, ix2 - ix) * max(0, iy2 - iy)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


class ByteTrackTracker(TrackerBase):
    name = "ByteTrack"

    def __init__(self, model: str = "yolov8n.pt", conf: float = 0.3):
        if not _ULTRA_OK:
            raise ImportError(
                f"ultralytics not installed ({_IMPORT_ERR}). "
                "Run: pip install ultralytics"
            )
        self._model = _YOLO(model)
        self._conf = conf
        self._target_id: int | None = None
        self._init_bbox: tuple | None = None
        self._last_bbox: tuple | None = None

    # ------------------------------------------------------------------
    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        self._init_bbox = tuple(int(v) for v in bbox)
        self._last_bbox = self._init_bbox
        self._target_id = None  # will re-lock to closest detection on next update
        return True

    # ------------------------------------------------------------------
    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        results = self._model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self._conf,
            verbose=False,
        )

        if not results or results[0].boxes is None:
            return False, self._last_bbox

        boxes = results[0].boxes
        if boxes.id is None:          # no tracked objects this frame
            return False, self._last_bbox

        ids = boxes.id.cpu().numpy().astype(int)
        xyxy = boxes.xyxy.cpu().numpy()

        # Convert to (x, y, w, h)
        xywh = [(int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                for x1, y1, x2, y2 in xyxy]

        # Lock onto nearest detection the first time (or after re-select)
        if self._target_id is None:
            self._target_id = self._find_closest(xywh, ids)
            if self._target_id is None:
                return False, self._last_bbox

        # Follow locked ID
        for tid, bbox in zip(ids, xywh):
            if tid == self._target_id:
                self._last_bbox = bbox
                return True, bbox

        # Target lost this frame but may reappear — keep last position
        return False, self._last_bbox

    # ------------------------------------------------------------------
    def _find_closest(self, boxes, ids):
        if not boxes or self._init_bbox is None:
            return None
        rx, ry, rw, rh = self._init_bbox
        rc = (rx + rw / 2, ry + rh / 2)
        best_id, best_dist = None, float("inf")
        for tid, (x, y, w, h) in zip(ids, boxes):
            bc = (x + w / 2, y + h / 2)
            dist = ((rc[0] - bc[0]) ** 2 + (rc[1] - bc[1]) ** 2) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_id = int(tid)
        return best_id
