"""
Tracker Lab – CSRT main entry point
====================================

Usage examples
--------------
# Interactive (no args)
python main.py

# Specific video file
python main.py --video path/to/video.mp4

# Webcam
python main.py --camera 0
"""

import argparse
import sys
from trackers import get_tracker
from utils.player import VideoPlayer


_DEFAULT_VIDEO = "/Users/gaurav/classic_tracker/video_test/nadir_crosswalk_ped.mp4"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tracker Lab – CSRT tracker",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video",  "-v", metavar="PATH",  help="Path to video file")
    src.add_argument("--camera", "-c", metavar="INDEX", type=int, help="Camera index (default 0)")
    return p


def ask_source() -> tuple:
    """Returns (source, label) where source is str path or int camera index."""
    print()
    raw = input(f"Video file path (or press ENTER for default: {_DEFAULT_VIDEO}): ").strip()
    if not raw:
        return _DEFAULT_VIDEO, _DEFAULT_VIDEO
    try:
        idx = int(raw)
        return idx, f"camera:{idx}"
    except ValueError:
        return raw, raw


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.video:
        source = args.video
    elif args.camera is not None:
        source = args.camera
    else:
        source, _ = ask_source()

    tracker = get_tracker("csrt")

    print()
    print(f"  Source  : {source}")
    print(f"  Tracker : {tracker.name}")
    print()
    print("  SPACE pause/resume  |  R reselect ROI  |  ←→ step  |  Q quit")
    print()

    player = VideoPlayer(source, [tracker], compare=False)
    player.run()


if __name__ == "__main__":
    main()
