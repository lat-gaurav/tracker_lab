#!/usr/bin/env python3
"""
run_app.py  —  Launch the Tracker Lab GUI.

Usage
-----
  python run_app.py
  python run_app.py --source /path/to/video.mp4
  python run_app.py --tracker kcf
  python run_app.py --preset pedestrian
"""
import argparse
import json
import sys
from pathlib import Path

from PyQt5.QtWidgets import QApplication

from app.main_window import MainWindow

_FALLBACK_SOURCE  = "/Users/gaurav/classic_tracker/video_test/nadir_crosswalk_ped.mp4"
_FALLBACK_TRACKER = "csrt"
_SESSION_PATH     = Path(__file__).parent / "config" / "session.json"


def _load_session():
    """Return (source, tracker) from last session, or hardcoded fallbacks."""
    if _SESSION_PATH.exists():
        try:
            data = json.loads(_SESSION_PATH.read_text())
            src = data.get("source", _FALLBACK_SOURCE)
            if data.get("is_webcam"):
                src = int(src)
            return src, data.get("tracker", _FALLBACK_TRACKER)
        except Exception:
            pass
    return _FALLBACK_SOURCE, _FALLBACK_TRACKER


def main():
    last_source, last_tracker = _load_session()

    parser = argparse.ArgumentParser(description="Tracker Lab")
    parser.add_argument("--source",  "-s", default=last_source,
                        help="Video file path or camera index")
    parser.add_argument("--tracker", "-t", default=last_tracker,
                        help="Tracker name (csrt, kcf, bytetrack, …)")
    parser.add_argument("--preset",  "-p", default="default",
                        help="CSRT preset name (default: default)")
    args = parser.parse_args()

    source = args.source
    try:
        source = int(source)
    except (ValueError, TypeError):
        pass

    app = QApplication(sys.argv)
    app.setApplicationName("Tracker Lab")

    win = MainWindow(source, tracker_name=args.tracker,
                     initial_preset=args.preset)
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
