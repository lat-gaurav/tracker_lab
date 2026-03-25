import os
import cv2
import numpy as np
import yaml
from .base import TrackerBase

_DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "configs", "csrt.yaml")


def _load_params(config_path: str) -> cv2.TrackerCSRT_Params:
    p = cv2.TrackerCSRT_Params()
    if not os.path.exists(config_path):
        return p

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    if cfg is None:
        return p

    _BOOL   = {"use_hog", "use_color_names", "use_gray", "use_rgb",
               "use_channel_weights", "use_segmentation"}
    _INT    = {"num_hog_channels_used", "admm_iterations", "number_of_scales",
               "histogram_bins", "background_ratio"}
    _FLOAT  = {"hog_clip", "hog_orientations", "filter_lr", "weights_lr",
               "histogram_lr", "padding", "template_size", "gsl_sigma",
               "kaiser_alpha", "cheb_attenuation", "scale_lr", "scale_step",
               "scale_model_max_area", "scale_sigma_factor", "psr_threshold"}
    _STRING = {"window_function"}

    for key, val in cfg.items():
        if not hasattr(p, key):
            print(f"[CSRT config] Unknown param '{key}' — skipped")
            continue
        if key in _BOOL:
            setattr(p, key, bool(val))
        elif key in _INT:
            setattr(p, key, int(val))
        elif key in _FLOAT:
            setattr(p, key, float(val))
        elif key in _STRING:
            setattr(p, key, str(val))

    return p


class CSRTTracker(TrackerBase):
    name = "CSRT"

    def __init__(self, config_path: str = _DEFAULT_CONFIG):
        self._config_path = config_path
        self._params = _load_params(config_path)
        self._tracker = None
        self._last_bbox = None

    def init(self, frame: np.ndarray, bbox: tuple) -> bool:
        self._tracker = cv2.TrackerCSRT_create(self._params)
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
