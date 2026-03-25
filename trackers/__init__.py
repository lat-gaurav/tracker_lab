from .csrt import CSRTTracker
from .kcf import KCFTracker

TRACKER_REGISTRY: dict = {
    "csrt": CSRTTracker,
    "kcf": KCFTracker,
}

UNAVAILABLE: dict = {}  # name -> reason string

def _try_register(name, import_fn):
    try:
        cls = import_fn()
        TRACKER_REGISTRY[name] = cls
    except Exception as e:
        UNAVAILABLE[name] = str(e)

_try_register("siamrpn", lambda: __import__("trackers.siamrpn", fromlist=["SiamRPNTracker"]).SiamRPNTracker)
_try_register("ostrack", lambda: __import__("trackers.ostrack", fromlist=["OSTrackTracker"]).OSTrackTracker)
_try_register("bytetrack", lambda: __import__("trackers.bytetrack", fromlist=["ByteTrackTracker"]).ByteTrackTracker)


def get_tracker(name: str):
    name = name.lower()
    if name in TRACKER_REGISTRY:
        return TRACKER_REGISTRY[name]()
    if name in UNAVAILABLE:
        raise RuntimeError(f"Tracker '{name}' not available: {UNAVAILABLE[name]}")
    raise ValueError(f"Unknown tracker '{name}'. Available: {list(TRACKER_REGISTRY)}")


def list_trackers():
    """Returns (available_names, unavailable_dict)."""
    return list(TRACKER_REGISTRY.keys()), dict(UNAVAILABLE)
