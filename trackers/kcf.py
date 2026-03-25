import os
import cv2
import numpy as np
import yaml
from .base import TrackerBase

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "kcf.yaml")


def _load_params(config_path: str) -> cv2.TrackerKCF_Params:
    p = cv2.TrackerKCF_Params()
    if not os.path.exists(config_path):
        return p

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        return p

    _BOOL  = {"resize", "split_coeff", "wrap_kernel", "compress_feature"}
    _INT   = {"desc_npca", "desc_pca", "compressed_size", "max_patch_size"}
    _FLOAT = {"sigma", "lambda_", "output_sigma_factor", "interp_factor",
              "pca_learning_rate", "detect_thresh"}

    for key, val in cfg.items():
        if not hasattr(p, key):
            print(f"[KCF config] Unknown param '{key}' — skipped")
            continue
        if key in _BOOL:
            setattr(p, key, bool(val))
        elif key in _INT:
            setattr(p, key, int(val))
        elif key in _FLOAT:
            setattr(p, key, float(val))

    return p


class KCFTracker(TrackerBase):
    name = "KCF"

    def __init__(self, config_path: str = _DEFAULT_CONFIG):
        self._config_path = config_path
        self._params = _load_params(config_path)
        self._tracker = None
        self._last_bbox = None

    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        self._tracker = cv2.TrackerKCF_create(self._params)
        ok = self._tracker.init(frame, bbox)
        self._last_bbox = bbox
        return ok

    def update(self, frame: np.ndarray) -> tuple[bool, tuple]:
        if self._tracker is None:
            return False, self._last_bbox
        ok, bbox = self._tracker.update(frame)
        if ok:
            self._last_bbox = bbox
        return ok, self._last_bbox
