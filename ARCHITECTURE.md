# Tracker Lab — Architecture Documentation

> Generated 2026-03-25  |  codebase: `/Users/gaurav/tracker_lab/`

---

## 1. High-Level Overview

Tracker Lab is a real-time, multi-tracker visual analysis tool built on PyQt5 + OpenCV.
It runs a single background `VideoThread` that reads frames, drives one or more trackers,
runs optional OBB detection, and emits annotated results back to the UI thread via Qt signals.

```
┌─────────────────────────────────────────────────────────────────────┐
│                          UI THREAD (Qt main)                        │
│                                                                     │
│   LaunchDialog ──► MainWindow ──────────────────────────────────┐  │
│                      │                                           │  │
│               ┌──────┼──────────┐              ┌────────────┐   │  │
│               │      │          │              │ControlPanel│   │  │
│          VideoWidget  │   Tabs   │              │  (right)   │   │  │
│          (QLabel)     │  panel   │              │            │   │  │
│                       │          │              │ StatsBar   │   │  │
│                       │          │              │ GraphPanel │   │  │
│                       └──────────┘              └────────────┘   │  │
└───────────────────────────────────────────────────────────────────┘
                              ▲  Qt Signals (queued, thread-safe)
                              │
                    ┌─────────┴──────────────────────────────┐
                    │         VideoThread (QThread)           │
                    │                                         │
                    │  cap ──► frame ──► trackers[] ──► emit  │
                    │                      │                  │
                    │              OBB detection              │
                    │              DetectionTracker           │
                    │              Assist features            │
                    └─────────────────────────────────────────┘
```

---

## 2. File Map

```
tracker_lab/
│
├── run_app.py               Entry point — args, session restore, QApplication
│
├── app/
│   ├── main_window.py       MainWindow + VideoWidget (UI thread)
│   ├── video_thread.py      VideoThread — all per-frame logic
│   ├── tracker_core.py      CSRTWrapper, SORTKalman, JumpDetector
│   ├── drawing.py           All OpenCV annotation drawing (pure functions)
│   ├── control_panel.py     Right-panel: StatsBar, ControlPanel (CSRT sliders)
│   ├── graph_panel.py       4 live pyqtgraph plots embedded in control panel
│   ├── param_defs.py        Central table of all tunable params + annotation defs
│   ├── widgets.py           ParamSlider, BoolParam, CollapsibleSection
│   ├── launch_dialog.py     Startup picker (video source + tracker)
│   └── presets/
│       ├── default.json
│       ├── fast.json
│       ├── pedestrian.json
│       └── vehicle.json
│
├── trackers/
│   ├── __init__.py          Registry + lazy loader (get_tracker, list_trackers)
│   ├── base.py              TrackerBase ABC (init, update)
│   ├── csrt.py              Thin wrapper → cv2.TrackerCSRT (used by VideoThread)
│   ├── kcf.py               Thin wrapper → cv2.TrackerKCF
│   ├── bytetrack.py         YOLO + ByteTrack adapter
│   ├── siamrpn.py           PySOT SiamRPN adapter
│   └── ostrack.py           OSTrack third-party adapter
│
├── config/
│   ├── default.json         User-saved defaults (loaded on startup)
│   └── session.json         Last source + tracker (restored on relaunch)
│
└── yolov26nobb.pt           OBB detection model (YOLOv8 OBB, MPS)
```

---

## 3. Class Diagram

```
TrackerBase (ABC)
  ├── CSRTTracker          trackers/csrt.py      → cv2.TrackerCSRT
  ├── KCFTracker           trackers/kcf.py       → cv2.TrackerKCF
  ├── ByteTrackTracker     trackers/bytetrack.py → ultralytics + lapx
  ├── SiamRPNTracker       trackers/siamrpn.py   → PySOT
  └── OSTrackTracker       trackers/ostrack.py   → third-party

CSRTWrapper              app/tracker_core.py
  ├── uses  cv2.TrackerCSRT (direct, via params object)
  ├── owns  SORTKalman      (optional, param-enabled)
  └── owns  JumpDetector

_GenericTrackerWrapper   app/video_thread.py
  └── wraps any TrackerBase for non-CSRT trackers

_DetTrack                app/video_thread.py    (SORT-style Kalman for detections)
DetectionTracker         app/video_thread.py
  └── owns  List[_DetTrack]

VideoThread (QThread)    app/video_thread.py
  ├── owns  List[CSRTWrapper | _GenericTrackerWrapper]  (_trackers)
  ├── owns  DetectionTracker                            (_det_tracker)
  └── uses  YOLO model (lazy-loaded)                   (_det_model)

VideoWidget (QLabel)     app/main_window.py
  └── emits roi_selected(tuple)

MainWindow (QMainWindow) app/main_window.py
  ├── owns  VideoWidget
  ├── owns  VideoThread
  ├── owns  ControlPanel   (CSRT tab only)
  └── owns  QTabWidget     (tracker tabs)

ControlPanel             app/control_panel.py
  ├── owns  StatsBar
  ├── owns  GraphPanel
  └── owns  CollapsibleSection[]  (via widgets.py)
```

---

## 4. Thread Architecture & Signal Map

Two threads; all cross-thread communication is via Qt queued signals (auto-connection).

```
UI THREAD                                    VIDEO THREAD
─────────────────────────────────────────    ─────────────────────────
MainWindow                                   VideoThread.run()
  │                                            │
  │  ── commands → _pending dict (Lock) ──►    │  _drain_pending()
  │     add_tracker(bbox)                      │    reads & clears _pending
  │     set_bbox(bbox)                         │    applies: params, trackers,
  │     set_params(dict)                       │             nudges, det settings,
  │     enable_detection(bool)                 │             assist settings
  │     enable_acq_assist(bool, margin)        │
  │     set_max_missed(n)                      │  per-frame loop:
  │     enable_intel_assist(bool)              │    advance frame (cv2.VideoCapture)
  │     enable_ai_acq(bool, interval, iou)     │    update each tracker
  │     remove_tracker(idx)                    │    run OBB detection (optional)
  │     nudge(idx, dx, dy)                     │    run AI Acquisition (optional)
  │     seek(frame_no)                         │    emit signals ──────────────────►
  │                                            │
  │  ◄── signals ──────────────────────────────│
  │                                            │
  ▼  frame_ready(np.ndarray, list, list)       │  emitted every ~33 ms
     → _on_frame_ready()                       │  args: BGR frame, results[], obb_polys[]
       → VideoWidget.show_frame()              │
       → apply_annotations_multi()             │
       → _augment_with_det_ai()                │

  ▼  stats_updated(dict)                       │  emitted with fps, ms, frame_no, total
     → ControlPanel.update_stats()             │

  ▼  tracker_lost(int, str)                    │  emitted when missed_count == max_missed
     → status bar message                      │  OR when jump is detected
       "T1 LOST — reason string"               │

  ▼  tracker_reinit(int)                       │  emitted on init / re-init
     → status bar message                      │
```

---

## 5. Per-Frame Processing Pipeline

Every iteration of `VideoThread.run()` follows this sequence:

```
START OF FRAME LOOP
       │
       ▼
  _drain_pending()          ← apply any UI commands queued since last frame
       │
       ▼
  Advance frame             ← cv2.VideoCapture.read()
  (or block if paused)      ← supports seek, step-back via frame buffer
       │
       ▼
  For each tracker i:
  ┌──────────────────────────────────────────────────────────────┐
  │  t.update(frame)  →  result dict                            │
  │                                                             │
  │  if ok:  missed_counts[i] = 0                               │
  │  else:   missed_counts[i] += 1                              │
  │          if == 1: diagnose loss reason → loss_reasons[i]    │
  │          if == max_missed: emit tracker_lost(i, reason)     │
  │                                                             │
  │  Jump check:                                                │
  │    if result["jump_event"].is_jump:                         │
  │      emit tracker_lost(i, jump_reason)                      │
  │      mark for removal                                       │
  │                                                             │
  │  Intelligent Assist (if enabled):                           │
  │    if area_ratio drifts outside [lo, hi] for N frames:      │
  │      reinit tracker with Shi-Tomasi refined bbox            │
  └──────────────────────────────────────────────────────────────┘
       │
       ▼
  Remove jumped trackers
       │
       ▼
  OBB Detection (if enabled, every frame):
  ┌──────────────────────────────────────────────────────────────┐
  │  YOLO.predict(frame, conf=thresh, device='mps')             │
  │  → _last_det_boxes  (raw OBB polygons, sent to UI)          │
  │  → DetectionTracker.update(aabbs)                           │
  │    → _stable_det_aabbs  (Kalman-smoothed, used by AI Acq)   │
  └──────────────────────────────────────────────────────────────┘
       │
       ▼
  AI Acquisition (if enabled):
  ┌──────────────────────────────────────────────────────────────┐
  │  Every ai_acq_interval frames per tracker:                  │
  │    find detection in _stable_det_aabbs with best IoU        │
  │    if IoU >= ai_acq_iou_min: reinit tracker on that box     │
  └──────────────────────────────────────────────────────────────┘
       │
       ▼
  emit frame_ready(frame, results, obb_polys)
  emit stats_updated(dict)
       │
       └── sleep to target ~30 FPS
```

---

## 6. CSRTWrapper — Tracker Core Detail

`app/tracker_core.py` — the full-featured CSRT tracker wrapper used when tracker = "csrt".

```
CSRTWrapper.init(frame, bbox, params)
  │
  ├── Build cv2.TrackerCSRT_Params from params dict
  │     FLOAT keys: filter_lr, weights_lr, histogram_lr, padding,
  │                 template_size, gsl_sigma, number_of_scales,
  │                 scale_lr, scale_step, psr_threshold,
  │                 admm_iterations, hog_clip, num_hog_channels_used
  │     BOOL  keys: use_hog, use_color_names, use_gray, use_rgb,
  │                 use_channel_weights, use_segmentation
  │     STR   keys: window_function
  │
  ├── cv2.TrackerCSRT_create(params).init(frame, bbox)
  ├── Capture NCC template (grayscale crop → 96×96 float)
  ├── Init SORTKalman  (if kalman_enabled=True)
  └── Init JumpDetector(dist_thresh, size_thresh, iou_thresh)

CSRTWrapper.update(frame, frame_no) → result dict
  │
  ├── if kalman: predict()  → kalman_pred (x,y,w,h)
  ├── cv2.TrackerCSRT.update(frame) → (ok, raw_box)
  │
  ├── if ok:
  │   ├── clamp raw_box to frame bounds
  │   ├── JumpDetector.check(raw, kalman_pred, frame_no)
  │   │     → JumpEvent(dist_ratio, area_ratio, iou, is_jump)
  │   ├── if kalman: correct(raw) → smoothed bbox
  │   ├── Append centre to trail (max 40 pts)
  │   ├── NCC confidence score  (_ncc → 0..1)
  │   └── return result{ok=True, bbox, conf, jump_event, ...}
  │
  └── if not ok:
      └── return result{ok=False, conf=0, ...}
```

### NCC Confidence

Template captured at `init`. Each frame:

```
  current_crop → resize to 96×96 → zero-mean / std-normalize
  template     → zero-mean / std-normalize
  NCC = mean(t_norm * r_norm)       (−1..1)
  conf = clip((NCC + 1) / 2, 0, 1)  (0..1)
```

Low conf (~< 0.35) signals the tracker is looking at a different appearance than at init.

---

## 7. JumpDetector

Detects implausible bbox teleports between consecutive frames.

```
JumpDetector.check(bbox, sort_pred, frame_no) → JumpEvent

  prediction  = sort_pred  (Kalman)
                OR linear extrapolation from prev 2 frames
                OR prev bbox (if only 1 frame seen)

  dist_ratio  = centre_distance(bbox, pred) / diag(pred)
  area_ratio  = area(bbox) / area(pred)
  iou         = intersection_over_union(bbox, pred)

  is_jump = (n_frames >= 5)  AND  (
      dist_ratio  > dist_thresh   [default 0.35]   OR
      area_ratio  > size_thresh   [default 1.50]   OR
      area_ratio  < 1/size_thresh [default 0.67]   OR
      iou         < iou_thresh    [default 0.35]
  )
```

Jump → `tracker_lost` signal fired, tracker removed immediately (not after coasting).

Loss reason format: `"Jump — dist=0.61>0.35, IoU=0.18<0.35"`

---

## 8. SORTKalman

SORT-style Kalman filter used inside `CSRTWrapper`.

```
State vector (7D):  [cx, cy, s, r, vx, vy, vs]
                      │   │  │  │   │   │   └─ scale velocity
                      │   │  │  │   │   └───── y velocity (px/frame)
                      │   │  │  │   └───────── x velocity (px/frame)
                      │   │  │  └───────────── aspect ratio (w/h)
                      │   │  └──────────────── area (w×h)
                      │   └─────────────────── centre y
                      └─────────────────────── centre x

Measurement (4D):  [cx, cy, s, r]

Transition:  constant-velocity model  (F[0,4]=F[1,5]=F[2,6]=1)
```

`kalman_pred` (x,y,w,h) is overlaid on video as the "K" ghost box.
Used by JumpDetector as the reference prediction.
Used by CSRTWrapper to optionally smooth the final bbox (`kalman_enabled=True`).

---

## 9. DetectionTracker (SORT for OBB detections)

`app/video_thread.py` — SORT-lite applied to the per-frame YOLO detections (not the UI trackers).

```
_DetTrack                    one track for one detected object
  state: [cx,cy,w,h,vcx,vcy,vw,vh]   (8D constant-velocity Kalman)
  hits:        int   — confirmed hits since creation
  time_since:  int   — frames since last matched detection
  age:         int   — total frames alive

DetectionTracker.update(det_aabbs: list[(x,y,w,h)])
  1. predict all existing _DetTracks
  2. greedy IoU matching (det ↔ track, threshold iou_thr=0.3)
  3. matched    → update track + increment hits
  4. unmatched  → create new _DetTrack
  5. old tracks → remove if time_since_update > max_age (3)
  6. return smoothed boxes for confirmed tracks (hits >= min_hits=2)
     → _stable_det_aabbs
```

Raw OBB polys from YOLO → `_last_det_boxes` (sent to UI for drawing).
Smoothed AABBs from DetectionTracker → `_stable_det_aabbs` (used by AI Acquisition).

---

## 10. Assist Features

Four independent features layered on top of the core tracker loop:

```
┌─────────────────────────────────────────────────────────────────────┐
│  Feature 8 — Acquisition Assist  (acq_assist)                      │
│                                                                     │
│  Trigger: on every tracker init (ROI click or reinit)               │
│  Action:  Shi-Tomasi corner detection in expanded (margin×) region  │
│           → tight bbox around dominant corner cluster               │
│  Effect:  Tracker initialises on a texture-rich sub-region          │
│  Control: "Acq Assist" button + margin spinbox (Assist tab)         │
│  NOTE:    NOT applied on thread start from saved config             │
│           (only when user explicitly toggles the button)            │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  Feature 9 — Intelligent Assist  (intel_assist)                    │
│                                                                     │
│  Trigger: every frame while tracking                                │
│  Condition: area_ratio drifts outside [ia_drift_lo, ia_drift_hi]   │
│             for ia_trigger_frames consecutive frames AND            │
│             ia_min_interval frames since last re-acq               │
│  Action:  Shi-Tomasi refinement → reinit tracker on refined bbox   │
│  Effect:  Self-corrects drift without user intervention             │
│  Control: "Intelligent Assist" button + drift/trigger spinboxes    │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  Feature 10 — AI Acquisition  (ai_acq)                             │
│                                                                     │
│  Trigger: every ai_acq_interval frames per tracker                 │
│  Condition: _stable_det_aabbs non-empty AND                        │
│             best IoU(tracker_bbox, det_box) >= ai_acq_iou_min      │
│  Action:  reinit tracker on best-matching stable detection bbox     │
│  Effect:  Locks onto YOLO-confirmed objects; recovers after loss    │
│  Init snap: on ROI placement, if AI Acq ON + detection within      │
│             near_val px, snap click to nearest detection            │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│  Feature 11 — Detection Cue Snap  (cue_snap)                       │
│                                                                     │
│  Trigger: on ROI placement only                                     │
│  Condition: click centre within near_val px of a detection centre  │
│  Action:  replace user bbox with detection's AABB                   │
│  Effect:  Easy precise init on detected objects                     │
│  Control: "Cue Snap" button + "Near value" spinbox                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 11. ROI Selection Flow

```
User clicks "Reselect ROI" or "Add Tracker"
  │
  ├── _update_snap_display()
  │     snap active? → _video.set_snap_radius(near_val)
  │     else         → _video.set_snap_radius(None)
  │
  ├── _video.start_roi_selection(drag = paused?)
  │
  │   [Video running]  click mode:
  │     mousePressEvent → _click_to_frame(pos) → roi_selected(bbox)
  │
  │   [Video paused]   drag mode:
  │     mouseReleaseEvent → _widget_rect_to_frame(rect) → roi_selected(bbox)
  │
  └── _on_roi_selected(bbox)
        │
        ├── AI Acq ON + det enabled + boxes exist:
        │     → _snap_to_nearest_detection()  (within near_val px)
        │
        ├── Cue Snap ON + det enabled + boxes exist:
        │     → _snap_to_detection()          (within near_val px)
        │
        └── else: use bbox as drawn
              │
              └── _thread.set_bbox(bbox)   (clears all + adds one)
                  _thread.add_tracker(bbox) (adds without clearing)

  [In VideoThread._drain_pending]
    ├── if acq_assist ON: _acquisition_assist(frame, bbox, margin)
    ├── _clamp_bbox(bbox, frame)   (returns None if < 8×8 → skip)
    └── tracker.init(frame, bbox, params)
```

**Coordinate mapping** (`VideoWidget._scale_info`):

```
  Widget coords ──► Frame coords
    pos_frame.x = (pos_widget.x - ox) * (fw / pw)
    pos_frame.y = (pos_widget.y - oy) * (fh / ph)

  where:
    pw, ph = self.pixmap().size()   (actual rendered pixmap)
    ox = (widget_w - pw) // 2      (letterbox offset x)
    oy = (widget_h - ph) // 2      (letterbox offset y)
```

---

## 12. Drawing Pipeline

All annotation is done in `app/drawing.py` — pure functions, no state.

```
frame_ready signal arrives in UI thread
  │
  ├── apply_annotations_multi(frame, results[], annotations{})
  │     per tracker (colour-coded T1–T4):
  │       _draw_bbox()         colored rect + corner brackets + AI-assist triangle
  │       _draw_conf_bar()     thin bar below bbox, width ∝ NCC conf
  │       _draw_trail()        fading polyline of past centres
  │       _draw_velocity()     arrowed line, length ∝ px/frame speed
  │       _draw_kalman()       dashed "K" rect from Kalman prediction
  │       _draw_coasting()     "T1 COASTING" label when missed < max_missed
  │       _draw_jump()         red frame border + metric readout on jump event
  │
  ├── draw_detections(frame, obb_polys[])
  │     per OBB polygon (bright yellow):
  │       corners_only=True  → corner bracket L-marks at each vertex
  │       corners_only=False → full polygon outline
  │
  └── _augment_with_det_ai()   (MainWindow, not drawing.py)
        marks result["ai_assist"]=True if tracker bbox overlaps detection
        → triggers AI-assist triangle indicator on bbox
```

Tracker colours (BGR):
```
  T1 — (0, 230,  80)   bright green
  T2 — (255, 180,  0)  cyan-blue
  T3 — (0, 140, 255)   orange
  T4 — (255,  0, 200)  purple-pink
  Det — (0, 220, 255)  yellow
```

---

## 13. Tracker Loss Lifecycle

```
ok=True  →  ok=True  →  ok=True  →  ok=False  →  ok=False  …  ok=False
                                        │               │            │
                                    miss=1          coasting    miss=max_missed
                                    diagnose        visible     tracker_lost(i, reason)
                                    reason          on screen   status: "T1 LOST — …"

OR:

ok=True  →  ok=True  →  ok=True  →  ok=True (but jump_event.is_jump)
                                        │
                                    tracker_lost(i, jump_reason)
                                    tracker removed immediately
                                    (no coasting)

Loss reasons:
  CSRT timeout: "CSRT peak response lost  (last conf 0.43)"
  Jump dist:    "Jump — dist=0.61>0.35"
  Jump IoU:     "Jump — IoU=0.18<0.35"
  Jump size:    "Jump — grew 2.3×>1.5"
  Combined:     "Jump — dist=0.45>0.35, IoU=0.12<0.35"
```

---

## 14. Tracker Registry

```
trackers/__init__.py

TRACKER_REGISTRY = {
  "csrt"      → CSRTTracker      ← always available (cv2)
  "kcf"       → KCFTracker       ← always available (cv2)
  "bytetrack" → ByteTrackTracker ← optional (ultralytics + lapx)
  "siamrpn"   → SiamRPNTracker   ← optional (PySOT)
  "ostrack"   → OSTrackTracker   ← optional (third_party/)
}

get_tracker(name) → TrackerBase instance
  raises RuntimeError  if optional dep missing
  raises ValueError    if name unknown
```

When tracker is "csrt", VideoThread uses `CSRTWrapper` directly (bypasses registry)
for full access to params, Kalman, jump detection, NCC confidence.
All other trackers go through `_GenericTrackerWrapper` (minimal result dict, no deep-dive).

---

## 15. Configuration & Persistence

Three layers of persistence, all JSON:

```
config/session.json          Restored on every launch
  source       string | int  last video path or webcam index
  is_webcam    bool
  tracker      string        last tracker name

config/default.json          User-saved defaults ("Save as Default" button)
  csrt {}                    all CSRT float + bool params + Kalman + Jump thresholds
  annotations {}             per-annotation on/off
  detection {}               conf_pct, max_dets, corners_only, near_val, cue_snap
  assist {}                  max_missed, acq_assist*, acq_margin, intel_assist,
                             ia_drift_lo/hi, ia_trigger_frames, ia_min_interval,
                             ai_acq, ai_acq_interval, ai_acq_iou_min
  roi {}                     width, height, nudge_step
  session {}                 source, is_webcam, tracker

  * acq_assist is loaded into UI state but NOT pushed to VideoThread on startup
    (pushed only when user explicitly toggles the button)

app/presets/*.json           Named presets (Presets section in control panel)
  meta {}                    name, description
  csrt {}                    CSRT params subset
  jump_detector {}           dist/size/iou thresholds
  kalman {}                  process_noise, measure_noise, kalman_enabled
```

---

## 16. Result Dict Schema

Every `tracker.update()` and `_last_results[i]` entry:

```python
{
  # Core
  "ok":            bool,          # tracker returned valid bbox this frame
  "bbox":          (x,y,w,h),     # Kalman-smoothed (or raw) bbox; None if not ok
  "raw_bbox":      (x,y,w,h),     # direct CSRT output before Kalman; None if not ok
  "conf":          float,         # NCC confidence 0..1 (0 if not ok)
  "area_ratio":    float,         # bbox_area / init_area

  # Motion
  "kalman_pred":   (x,y,w,h),     # Kalman prediction for this frame; None if disabled
  "centre_trail":  [(cx,cy), …],  # last 40 frame centres
  "velocity":      (vx,vy,vs,0),  # px/frame from Kalman state

  # Jump detection
  "jump_event":    JumpEvent | None,

  # History (last 150 frames)
  "conf_history":  [float, …],
  "scale_history": [float, …],
  "dist_history":  [float, …],    # JumpDetector dist_ratio history
  "iou_history":   [float, …],    # JumpDetector iou history
  "w_history":     [int, …],
  "h_history":     [int, …],
  "total_jumps":   int,

  # Added by VideoThread after update()
  "coasting":      bool,          # ok=False but within max_missed window
  "missed_frames": int,           # consecutive frames since last ok
  "ai_assist":     bool,          # True if bbox overlaps a detection (set by MainWindow)
}
```

---

## 17. Control Panel (CSRT tab only)

The right-side `ControlPanel` is only shown for the "csrt" tracker tab.

```
ControlPanel (340 px fixed width)
│
├── StatsBar (always visible, no scroll)
│     FPS | track_ms | Fr N/total | Conf X.XX | Jumps N
│
└── QScrollArea
      │
      ├── CollapsibleSection "Presets"
      │     QComboBox + Load + Save as…  ←→ app/presets/*.json
      │
      ├── CollapsibleSection "Annotations"
      │     BoolParam × 7  (bbox, trail, velocity, kalman,
      │                     jump_overlay, conf_bar, template)
      │
      ├── CollapsibleSection "CSRT Features"
      │     BoolParam × 6  (use_hog, color_names, gray, rgb,
      │                     channel_weights, segmentation)
      │
      ├── CollapsibleSection "CSRT Parameters"
      │     ParamSlider × 13  (filter_lr … num_hog_channels_used)
      │
      ├── CollapsibleSection "Jump Detector"
      │     ParamSlider × 3  (dist_thresh, size_thresh, iou_thresh)
      │     (threshold lines in GraphPanel kept in sync)
      │
      ├── CollapsibleSection "Kalman Predictor"
      │     BoolParam "Enable Kalman"
      │     ParamSlider × 2  (process_noise, measure_noise)
      │
      └── CollapsibleSection "Live Graphs"
            GraphPanel
              ├── NCC Confidence  (green,   0..1,   ref line 0.35)
              ├── Area Scale      (blue,    0..2,   ref line 1.0)
              ├── Jump: dist      (red,     0..1.2, threshold line)
              └── Jump: IoU       (green,   0..1,   threshold line)
```

---

## 18. MainWindow Tab Layout

```
MainWindow
│
├── [left]  VideoWidget (QLabel, expands to fill)
│     aspect-ratio-preserving pixmap
│     overlay: ROI selection box + snap-radius circle
│
├── [center-bottom]  frame slider + control bar
│     ◀Step | ⏸Pause | Step▶ | Reselect ROI | Add Tracker
│     Remove Tracker | tracker combo | nudge WASD | ROI size spinboxes
│     💾 Save as Default | ↺ Factory Reset
│
└── [right]  QTabWidget (400 px fixed, one tab per tracker type)
      ├── CSRT tab      → ControlPanel (full deep-dive)
      ├── KCF tab       → minimal placeholder
      ├── ByteTrack tab → config editor
      ├── SiamRPN tab   → config editor
      ├── OSTrack tab   → config editor
      └── Detect tab    → OBB detection controls + Assist controls
            Detection:  ON/OFF, conf%, max dets, corners-only
            Cue Snap:   ON/OFF, Near value spinbox
            Acq Assist: ON/OFF, search margin
            Intel Assist: ON/OFF, drift lo/hi, trigger, interval
            AI Acquisition: ON/OFF, reinit interval, min IoU
```
