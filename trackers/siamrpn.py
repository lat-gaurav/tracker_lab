"""
SiamRPN tracker via PySOT.

Setup:
    git clone https://github.com/STVIR/pysot.git
    cd pysot && pip install -e .
    # Download a SiamRPN model from the PySOT Model Zoo:
    # https://github.com/STVIR/pysot/blob/master/MODEL_ZOO.md
    # Place files at:
    #   models/siamrpn/config.yaml
    #   models/siamrpn/model.pth
"""

import os
import numpy as np
from .base import TrackerBase

_MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "siamrpn")
_CONFIG = os.path.join(_MODEL_DIR, "config.yaml")
_WEIGHTS = os.path.join(_MODEL_DIR, "model.pth")

try:
    import torch
    from pysot.core.config import cfg
    from pysot.models.model_builder import ModelBuilder
    from pysot.tracker.tracker_builder import build_tracker as _build
except ImportError as _e:
    raise ImportError(
        f"PySOT not installed ({_e}). "
        "See requirements_optional.txt for setup instructions."
    ) from _e


class SiamRPNTracker(TrackerBase):
    name = "SiamRPN"

    def __init__(self):
        if not os.path.exists(_CONFIG) or not os.path.exists(_WEIGHTS):
            raise FileNotFoundError(
                f"SiamRPN model files not found.\n"
                f"  Expected config : {_CONFIG}\n"
                f"  Expected weights: {_WEIGHTS}\n"
                "Download from https://github.com/STVIR/pysot/blob/master/MODEL_ZOO.md"
            )
        cfg.merge_from_file(_CONFIG)
        cfg.CUDA = torch.cuda.is_available()
        device = torch.device("cuda" if cfg.CUDA else "cpu")
        model = ModelBuilder()
        model.load_state_dict(torch.load(_WEIGHTS, map_location=device))
        model = model.eval().to(device)
        self._tracker = _build(model)
        self._last_bbox = None

    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        x, y, w, h = [int(v) for v in bbox]
        self._tracker.init(frame, [x, y, w, h])
        self._last_bbox = bbox
        return True

    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        out = self._tracker.track(frame)
        bbox = out["bbox"]           # [x, y, w, h]
        score = out.get("best_score", 1.0)
        ok = score > 0.3
        result = tuple(int(v) for v in bbox)
        if ok:
            self._last_bbox = result
        return ok, self._last_bbox
