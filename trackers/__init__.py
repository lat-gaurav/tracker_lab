from .csrt import CSRTTracker

TRACKER_REGISTRY: dict = {
    "csrt": CSRTTracker,
}


def get_tracker(name: str):
    name = name.lower()
    if name in TRACKER_REGISTRY:
        return TRACKER_REGISTRY[name]()
    raise ValueError(f"Unknown tracker '{name}'. Available: {list(TRACKER_REGISTRY)}")


def list_trackers():
    """Returns (available_names, unavailable_dict)."""
    return list(TRACKER_REGISTRY.keys()), {}
