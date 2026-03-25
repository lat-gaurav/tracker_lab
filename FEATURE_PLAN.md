# Tracker Lab — Sightline EAN Feature Replication Plan
# Date: 2026-03-24
# Backup: app_backup_20260324_164816/

---

## Current State (what we have)
- CSRT tracker with Kalman filter, NCC confidence, jump detector, trail, velocity arrow
- Multi-tracker support (up to 4), per-tracker colour coding
- KCF + generic tracker adapter (OStrack, SiamRPN, ByteTrack stubs)
- OBB detection (YOLOv8 OBB) toggleable, corner-bracket annotation, top-N filter
- Tab-based settings panel, detection tab, pause/step/seek controls
- Drag (paused) / click (running) ROI selection

---

## Sightline Features — Feasibility Assessment

### TIER 1 — Directly replicable now (uses what we already have)

| # | Feature | How to add |
|---|---------|------------|
| 1 | **Track box size + nudge** (§2, §4.3.3) | Already have W/H spinboxes. Add nudge (arrow key offsets on active tracker bbox). |
| 2 | **Max Missed Frames** (§7.2) | Add `max_missed` param to `CSRTWrapper`; auto-drop tracker after N consecutive `ok=False` frames; emit `tracker_lost`. |
| 3 | **Coasting state display** (§6.1) | When `ok=False` but within missed-frames window: draw bbox from Kalman ghost in a distinct "coasting" style (already have K-ghost). Show "COASTING" label. |
| 4 | **Reinitialize Primary** (§4.6) | "Reinit" button that calls `tracker.init(frame, last_bbox, params)` without changing the bbox — re-runs acquisition logic on the current position. |
| 5 | **Corner-bracket reticle** (§4, figures) | Already done for detection. Apply same style to tracker bbox (replace full rect with corner brackets). |
| 6 | **Max Tracks config** (§7.1) | Already capped at 4. Expose via spinbox (1–4) in CSRT panel. |
| 7 | **Tracking mode selector** (§3) | Add a `mode` param combo: Vehicle / Person / Drone / Stationary. Pass to CSRTWrapper; adjust internal CSRT params per mode (e.g., templateSize, PSR threshold). |

---

### TIER 2 — Replicable with moderate effort

| # | Feature | Effort | Notes |
|---|---------|--------|-------|
| 8 | **Acquisition Assist** (§4.3) | Medium | On tracker init, run a local search (e.g. template match or Harris corner search) around the clicked point to find the best-fitting tight bbox. Replace user bbox with found bbox. |
| 9 | **Intelligent Assist** (§4.4) | Medium | Periodically re-run acquisition-assist logic on the current frame when area_ratio changes significantly. Migrate to new bbox over N frames (blend old→new). |
| 10 | **Forced Coasting modes** (§7.5) | Medium | Add `freeze_mode` enum: `NONE / FREEZE_UPDATES / FREEZE_SEARCH / FREEZE_PROP`. `FREEZE_SEARCH` = skip template match, propagate via velocity only. `FREEZE_UPDATES` = match but don't update template. `FREEZE_PROP` = propagate via registration delta only. |
| 11 | **Detection Track Cueing** (§4.7) | Medium | When detection is ON, clicking near an OBB detection box auto-initialises a tracker on that detection bbox (within nearVal radius). No manual ROI draw needed. |
| 12 | **NearVal** (§7.3) | Small | Add a `near_val` spinbox (pixels). Used by click-to-track: snap click to nearest detection/existing-tracker within radius. |
| 13 | **AI Track Assist indicator** (§4.5.1) | Small | When detection bbox IoU with tracker bbox > threshold, draw a small downward triangle above the tracker box to indicate AI is assisting. |

---

### TIER 3 — Aspirational / complex

| # | Feature | Effort | Notes |
|---|---------|--------|-------|
| 14 | **Precision Acquisition** (§4.8) | High | Buffer the last N seconds of frames. On trigger, user draws ROI on a past frame; tracker catches up to current time by replaying buffered frames. Needs frame ring-buffer in VideoThread. |
| 15 | **Zoom/Roll Smoothing** (§5.2) | High | Requires camera registration (optical flow or homography) to estimate inter-frame zoom + rotation. Apply EMA smoothing; adjust tracker search window accordingly. |
| 16 | **Person vs Vehicle mode transition** (§7.6) | Medium | Switch CSRT internal params (template size, search radius, PSR threshold) without resetting track state when mode combo changes. |
| 17 | **Twenty simultaneous tracks** (§7.1) | Low | Raise `_MAX_TRACKERS` cap. Our architecture already supports N trackers; only UI needs updating. |

---

## Suggested Implementation Order

### Sprint 1 — Core tracking quality
1. Nudge with arrow keys (Tier 1 #1)
2. Max Missed Frames + auto-drop (Tier 1 #2)
3. Coasting state label on video (Tier 1 #3)
4. Reinit button (Tier 1 #4)
5. Tracking mode selector (Vehicle/Person/Drone) (Tier 1 #7)

### Sprint 2 — Acquisition & assist
6. NearVal spinbox (Tier 2 #12)
7. Detection Track Cueing — click near OBB to init tracker (Tier 2 #11)
8. AI assist triangle indicator (Tier 2 #13)
9. Acquisition Assist on init (Tier 2 #8)

### Sprint 3 — Advanced
10. Forced Coasting modes (Tier 2 #10)
11. Intelligent Assist (Tier 2 #9)
12. Precision Acquisition frame buffer (Tier 3 #14)

---

## Features NOT replicable (hardware/protocol specific)
- IDD/UDP command & control protocol (Sightline OEM hardware)
- MISB Precision Time Stamps (network video stream metadata)
- OEM hardware licensing / application bits
- Multi-channel processing (1750/4100 OEM specific)
- Scene tracking via registration telemetry (requires gimbal integration)
