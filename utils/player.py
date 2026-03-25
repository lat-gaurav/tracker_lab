"""
Core video player loop with OpenCV window.

Controls
--------
SPACE       pause / resume
R           reselect ROI (pauses, prompts new ROI, then resumes)
RIGHT / D   step one frame forward  (while paused)
LEFT  / A   step one frame backward (while paused, file only)
Q / ESC     quit
Trackbar    scrub to any frame      (file only; only active while paused)
"""

import time
import cv2
import numpy as np
from typing import List

from trackers.base import TrackerBase
from utils.overlay import COLORS, draw_bbox, draw_hud, draw_help, draw_divider

_WIN = "Tracker Lab"
_ROI_WIN = "Select ROI  [ENTER confirm | C cancel]"


class VideoPlayer:

    def __init__(
        self,
        source,                        # str path | int camera index
        trackers: List[TrackerBase],
        compare: bool = False,         # side-by-side if True and len==2
    ):
        self.source = source
        self.trackers = trackers
        self.compare = compare and len(trackers) == 2
        self.is_file = isinstance(source, str)

        # Runtime state
        self._paused = False
        self._frame_idx = 0
        self._total_frames = 0
        self._current_frame: np.ndarray | None = None
        self._results: list[tuple[bool, tuple | None]] = []
        self._initialized = False
        self._seek_to: int | None = None   # set by trackbar callback
        self._new_frame = False            # True when current_frame just changed
        # Per-tracker timing: exponential moving average of update() duration (ms)
        self._track_ms: list[float] = [0.0] * len(trackers)
        self._EMA_ALPHA = 0.15             # smoothing factor (higher = more reactive)

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            print(f"[ERROR] Cannot open source: {self.source!r}")
            return

        self._total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.is_file else 0
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_delay_ms = max(1, int(1000 / video_fps))

        cv2.namedWindow(_WIN, cv2.WINDOW_NORMAL)

        has_trackbar = self.is_file and self._total_frames > 1
        if has_trackbar:
            cv2.createTrackbar("Frame", _WIN, 0, self._total_frames - 1, self._on_trackbar)

        # ---- read first frame ----
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Cannot read from source.")
            cap.release()
            return
        self._current_frame = frame
        self._frame_idx = 0
        self._results = [(False, None)] * len(self.trackers)

        # ---- first ROI selection ----
        self._select_and_init(frame)

        prev_time = time.time()

        # ---- main loop ----
        while True:
            # --- handle trackbar seek (only while paused) ---
            if self._seek_to is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_to)
                ret, frame = cap.read()
                if ret:
                    self._current_frame = frame
                    self._frame_idx = self._seek_to
                    self._new_frame = True
                self._seek_to = None

            # --- advance frame if playing ---
            elif not self._paused:
                ret, frame = cap.read()
                if not ret:
                    self._paused = True
                    print("[INFO] End of video. Paused.")
                else:
                    self._current_frame = frame
                    self._frame_idx += 1
                    self._new_frame = True
                    if has_trackbar:
                        cv2.setTrackbarPos("Frame", _WIN, min(self._frame_idx, self._total_frames - 1))

            # --- update trackers only on new frames ---
            if self._new_frame and self._initialized:
                self._results = []
                for i, t in enumerate(self.trackers):
                    t0 = time.perf_counter()
                    ok, bbox = t.update(self._current_frame)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    # exponential moving average
                    if self._track_ms[i] == 0.0:
                        self._track_ms[i] = elapsed_ms
                    else:
                        self._track_ms[i] = (self._EMA_ALPHA * elapsed_ms
                                             + (1 - self._EMA_ALPHA) * self._track_ms[i])
                    self._results.append((ok, bbox))
                self._new_frame = False

            # --- FPS ---
            now = time.time()
            fps = 1.0 / max(now - prev_time, 1e-6)
            prev_time = now

            # --- render ---
            display = self._render(fps)
            cv2.imshow(_WIN, display)

            # --- key handling ---
            wait = frame_delay_ms if not self._paused else 30
            key = cv2.waitKey(wait) & 0xFF

            if key in (ord("q"), 27):          # Q / ESC → quit
                break

            elif key == ord(" "):              # SPACE → pause/resume
                self._paused = not self._paused

            elif key in (ord("r"), ord("R")):  # R → reselect ROI
                self._paused = True
                self._select_and_init(self._current_frame)
                self._paused = False

            elif key in (83, ord("d")):        # RIGHT / D → step forward
                if self._paused:
                    ret, frame = cap.read()
                    if ret:
                        self._current_frame = frame
                        self._frame_idx += 1
                        self._new_frame = True
                        if has_trackbar:
                            cv2.setTrackbarPos("Frame", _WIN, min(self._frame_idx, self._total_frames - 1))

            elif key in (81, ord("a")):        # LEFT / A → step backward
                if self._paused and self.is_file:
                    target = max(0, self._frame_idx - 2)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    ret, frame = cap.read()
                    if ret:
                        self._current_frame = frame
                        self._frame_idx = target
                        self._new_frame = True
                        if has_trackbar:
                            cv2.setTrackbarPos("Frame", _WIN, self._frame_idx)

        cap.release()
        cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # Trackbar callback
    # ------------------------------------------------------------------

    def _on_trackbar(self, pos: int):
        if self._paused and self.is_file:
            self._seek_to = pos

    # ------------------------------------------------------------------
    # ROI selection + tracker init
    # ------------------------------------------------------------------

    def _select_and_init(self, frame: np.ndarray):
        # Show a clean copy for selection
        preview = frame.copy()
        cv2.putText(
            preview,
            "Draw ROI then press ENTER  (C to cancel)",
            (8, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 220, 220),
            1,
            cv2.LINE_AA,
        )
        bbox = cv2.selectROI(_ROI_WIN, preview, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow(_ROI_WIN)

        if bbox == (0, 0, 0, 0):
            return  # user cancelled — keep current state

        for t in self.trackers:
            t.init(frame, bbox)

        self._results = [(True, bbox)] * len(self.trackers)
        self._initialized = True

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def _render(self, fps: float) -> np.ndarray:
        base = self._current_frame

        if self.compare:
            panels = []
            for i, (t, (ok, bbox)) in enumerate(zip(self.trackers, self._results)):
                panel = base.copy()
                color = COLORS[i % len(COLORS)]
                if ok and bbox:
                    draw_bbox(panel, bbox, color, t.name)
                draw_hud(panel, t.name, self._frame_idx, fps,
                         self._paused, ok, self._track_ms[i])
                draw_help(panel)
                panels.append(panel)
            display = np.hstack(panels)
            draw_divider(display)
        else:
            display = base.copy()
            for i, (t, (ok, bbox)) in enumerate(zip(self.trackers, self._results)):
                color = COLORS[i % len(COLORS)]
                if ok and bbox:
                    draw_bbox(display, bbox, color, t.name)
            combined_name = " | ".join(t.name for t in self.trackers)
            all_ok = all(ok for ok, _ in self._results) if self._results else False
            total_ms = sum(self._track_ms)
            draw_hud(display, combined_name, self._frame_idx, fps,
                     self._paused, all_ok, total_ms)
            draw_help(display)

        return display
