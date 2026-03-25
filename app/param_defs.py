"""
Central definitions for every tunable parameter and annotation toggle.
UI widgets and preset loading are both generated from these tables.
"""
from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class ParamDef:
    key:      str
    label:    str
    min_val:  float
    max_val:  float
    default:  float
    step:     float
    decimals: int      # 0 → integer display


# ── CSRT continuous parameters ──────────────────────────────────────────────

CSRT_FLOAT_PARAMS: List[ParamDef] = [
    ParamDef("filter_lr",             "Filter LR",         0.001, 0.20,  0.020,  0.001, 3),
    ParamDef("weights_lr",            "Weights LR",        0.001, 0.20,  0.020,  0.001, 3),
    ParamDef("histogram_lr",          "Histogram LR",      0.001, 0.20,  0.040,  0.001, 3),
    ParamDef("padding",               "Padding",           1.0,   6.0,   3.0,    0.1,   1),
    ParamDef("template_size",         "Template Size",     50,    400,   200,    10,    0),
    ParamDef("gsl_sigma",             "GSL Sigma",         0.1,   5.0,   1.0,    0.1,   1),
    ParamDef("number_of_scales",      "Num Scales",        1,     64,    33,     1,     0),
    ParamDef("scale_lr",              "Scale LR",          0.001, 0.10,  0.025,  0.001, 3),
    ParamDef("scale_step",            "Scale Step",        1.005, 1.10,  1.020,  0.005, 3),
    ParamDef("psr_threshold",         "PSR Threshold",     0.005, 0.15,  0.035,  0.001, 3),
    ParamDef("admm_iterations",       "ADMM Iterations",   1,     10,    4,      1,     0),
    ParamDef("hog_clip",              "HOG Clip",          0.05,  0.50,  0.20,   0.01,  2),
    ParamDef("num_hog_channels_used", "HOG Channels",      1,     18,    18,     1,     0),
]

# ── CSRT boolean feature toggles ────────────────────────────────────────────

CSRT_BOOL_PARAMS: List[Tuple[str, str, bool]] = [
    # (key, label, default)
    ("use_hog",             "Use HOG",             True),
    ("use_color_names",     "Color Names",         True),
    ("use_gray",            "Grayscale",           True),
    ("use_rgb",             "Use RGB",             False),
    ("use_channel_weights", "Channel Weights",     True),
    ("use_segmentation",    "Segmentation",        True),
]

# ── Jump detector ────────────────────────────────────────────────────────────

JUMP_PARAMS: List[ParamDef] = [
    ParamDef("dist_thresh",  "Dist Threshold",  0.05, 2.0, 0.35, 0.01, 2),
    ParamDef("size_thresh",  "Size Threshold",  1.05, 5.0, 1.50, 0.05, 2),
    ParamDef("iou_thresh",   "IoU Threshold",   0.00, 0.9, 0.35, 0.01, 2),
]

# ── Kalman ────────────────────────────────────────────────────────────────────

KALMAN_PARAMS: List[ParamDef] = [
    ParamDef("kalman_process_noise", "Process Noise", 0.0001, 1.0, 0.010, 0.001, 4),
    ParamDef("kalman_measure_noise", "Measure Noise", 0.0010, 2.0, 0.100, 0.010, 3),
]

# ── Annotation toggles ───────────────────────────────────────────────────────

ANNOTATION_DEFS: List[Tuple[str, str, bool]] = [
    # (key, label, default_on)
    ("bbox",          "Bounding Box",       True),
    ("trail",         "Centre Trail",       True),
    ("velocity",      "Velocity Arrow",     True),
    ("kalman",        "Kalman Prediction",  True),
    ("jump_overlay",  "Jump Overlay",       True),
    ("conf_bar",      "Confidence Bar",     True),
    ("template",      "Template Snapshot",  False),
]

# ── Default full params dict (for bootstrapping before preset loads) ─────────

def default_params() -> dict:
    p = {}
    for d in CSRT_FLOAT_PARAMS:
        p[d.key] = d.default
    for key, _, default in CSRT_BOOL_PARAMS:
        p[key] = default
    for d in JUMP_PARAMS:
        p[d.key] = d.default
    for d in KALMAN_PARAMS:
        p[d.key] = d.default
    p["kalman_enabled"] = False
    return p
