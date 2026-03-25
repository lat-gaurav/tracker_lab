"""
Tracker Lab – main entry point
==============================

Usage examples
--------------
# Interactive menu (no args)
python main.py

# Specific tracker + video file
python main.py --tracker csrt --video path/to/video.mp4

# Webcam
python main.py --tracker kcf --camera 0

# Side-by-side comparison of two trackers
python main.py --compare csrt kcf --video path/to/video.mp4

Available trackers
------------------
  csrt        OpenCV CSRT (always available)
  kcf         OpenCV KCF  (always available)
  siamrpn     PySOT SiamRPN  (requires setup – see requirements_optional.txt)
  ostrack     OSTrack ViT    (requires setup – see requirements_optional.txt)
  bytetrack   YOLO + ByteTrack (requires: pip install ultralytics)
"""

import argparse
import sys
from trackers import get_tracker, list_trackers
from utils.player import VideoPlayer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Tracker Lab – compare object trackers on video",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--video",  "-v", metavar="PATH",  help="Path to video file")
    src.add_argument("--camera", "-c", metavar="INDEX", type=int, help="Camera index (default 0)")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--tracker", "-t", metavar="NAME",
                      help="Single tracker name")
    mode.add_argument("--compare", "-C", nargs=2, metavar=("T1", "T2"),
                      help="Run two trackers side-by-side")
    return p


# ---------------------------------------------------------------------------
# Interactive menus
# ---------------------------------------------------------------------------

def _print_tracker_menu(available, unavailable):
    print()
    print("┌─────────────────────────────────────────┐")
    print("│           Tracker Lab – trackers         │")
    print("├────┬────────────────┬────────────────────┤")
    all_names = list(available) + list(unavailable)
    for i, name in enumerate(all_names, 1):
        tag = "OK " if name in available else "N/A"
        note = "" if name in available else f"  ← {unavailable[name][:38]}"
        print(f"│ {i:<2} │ {name:<14} │ {tag}{note}")
    print("└────┴────────────────┴────────────────────┘")


def ask_trackers(available, unavailable) -> list:
    _print_tracker_menu(available, unavailable)
    all_names = list(available) + list(unavailable)

    while True:
        raw = input(
            "\nEnter tracker name(s) or number(s).\n"
            "  One tracker  →  python main.py --tracker csrt\n"
            "  Two trackers →  python main.py --compare csrt kcf  (side-by-side)\n"
            "Selection: "
        ).strip()

        if not raw:
            continue

        parts = [p.strip() for p in raw.replace(",", " ").split()]
        chosen = []
        ok = True
        for p in parts:
            if p.isdigit():
                idx = int(p) - 1
                if 0 <= idx < len(all_names):
                    chosen.append(all_names[idx])
                else:
                    print(f"  [!] No tracker #{p}")
                    ok = False
                    break
            else:
                chosen.append(p.lower())

        if not ok:
            continue

        # validate
        bad = [n for n in chosen if n not in available]
        if bad:
            for b in bad:
                if b in unavailable:
                    print(f"  [!] '{b}' not available: {unavailable[b]}")
                else:
                    print(f"  [!] Unknown tracker '{b}'")
            continue

        return chosen


_DEFAULT_VIDEO = "/Users/gaurav/classic_tracker/video_test/nadir_crosswalk_ped.mp4"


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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = build_parser()
    args = parser.parse_args()

    available, unavailable = list_trackers()

    if not available:
        print("[ERROR] No trackers available. Install opencv-contrib-python.")
        sys.exit(1)

    # ---- resolve source ----
    if args.video:
        source = args.video
    elif args.camera is not None:
        source = args.camera
    else:
        source, _ = ask_source()

    # ---- resolve trackers ----
    compare = False
    if args.compare:
        names = args.compare
        compare = True
    elif args.tracker:
        names = [args.tracker]
    else:
        names = ask_trackers(available, unavailable)
        compare = len(names) == 2

    # instantiate
    trackers = []
    for n in names:
        try:
            trackers.append(get_tracker(n))
        except Exception as e:
            print(f"[ERROR] {e}")
            sys.exit(1)

    print()
    print(f"  Source  : {source}")
    print(f"  Tracker : {' vs '.join(t.name for t in trackers)}")
    print(f"  Mode    : {'compare (side-by-side)' if compare else 'single'}")
    print()
    print("  SPACE pause/resume  |  R reselect ROI  |  ←→ step  |  Q quit")
    print()

    player = VideoPlayer(source, trackers, compare=compare)
    player.run()


if __name__ == "__main__":
    main()
