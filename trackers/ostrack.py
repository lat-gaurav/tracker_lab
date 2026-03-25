"""
OStrack tracker (One-Stream Tracking).

Setup:
    git clone https://github.com/botaoye/OSTrack.git third_party/OSTrack
    cd third_party/OSTrack
    pip install -r requirements.txt
    # Download pretrained weights from the OSTrack repo releases:
    # https://github.com/botaoye/OSTrack
    # Place under: models/ostrack/ostrack256.pth  (or ostrack384.pth)
    # Then update MODEL_PATH below or pass via --ostrack-weights flag.
"""

import os
import sys
import numpy as np
from .base import TrackerBase

_THIRD_PARTY = os.path.join(os.path.dirname(__file__), "..", "third_party", "OSTrack")
_MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "ostrack", "ostrack256.pth")

if not os.path.isdir(_THIRD_PARTY):
    raise ImportError(
        f"OSTrack repo not found at {_THIRD_PARTY}. "
        "Clone it with: git clone https://github.com/botaoye/OSTrack.git third_party/OSTrack"
    )

sys.path.insert(0, _THIRD_PARTY)
try:
    import torch
    from lib.test.evaluation.environment import env_settings
    from lib.test.tracker.ostrack import OSTrack as _OSTrack
    from lib.config.ostrack.config import cfg as _cfg, update_config_from_file
except Exception as _e:
    raise ImportError(
        f"OSTrack import failed ({_e}). "
        "See requirements_optional.txt for setup instructions."
    ) from _e


class OSTrackTracker(TrackerBase):
    name = "OStrack"

    def __init__(self, model_path: str = _MODEL_PATH):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"OSTrack weights not found at: {model_path}\n"
                "Download from https://github.com/botaoye/OSTrack"
            )
        cfg_file = os.path.join(_THIRD_PARTY, "experiments", "ostrack", "vitb_256_mae_ce_32x4_ep300.yaml")
        update_config_from_file(cfg_file)
        self._tracker = _OSTrack(_cfg, model_path)
        self._last_bbox = None
        self._frame_id = 0

    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        x, y, w, h = [int(v) for v in bbox]
        self._tracker.initialize(frame, {"init_bbox": [x, y, x + w, y + h]})
        self._last_bbox = bbox
        self._frame_id = 0
        return True

    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        self._frame_id += 1
        out = self._tracker.track(frame, self._frame_id)
        pred = out.get("target_bbox")   # [x1, y1, x2, y2]
        score = out.get("conf_score", 1.0)
        if pred is None:
            return False, self._last_bbox
        x1, y1, x2, y2 = [int(v) for v in pred]
        bbox = (x1, y1, x2 - x1, y2 - y1)
        ok = score > 0.3
        if ok:
            self._last_bbox = bbox
        return ok, self._last_bbox
