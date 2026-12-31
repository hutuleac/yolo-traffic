# Intersection Traffic Analytics

Vehicle detection + tracking on night intersection footage → directional counts by class,
modal split, queue wait, and inferred traffic-signal cycle.

Seeded by copying `track.py` / `process.py` from the café repo (`~/Projects/YOLO`). **The café
`CLAUDE.md` constraints do not apply here** — several are actively false for traffic. Plan:
`docs/plan.md`.

## Stack

Python 3.12 in `.venv`, managed by `uv`. Run everything as `uv run python ...`.

ultralytics (YOLO26s + ByteTrack) · supervision · opencv · pandas + pyarrow · matplotlib · pytest.
`lap` is required by `model.track()` but not declared by ultralytics — it must stay in
`requirements.txt`.

## Commands

```bash
uv run pytest                                       # 20 tests
uv run python step0.py Input-videos/*.MOV           # Step 0 gate: resolution + camera drift
uv run python fleet.py output/<video-stem>          # zone-free: modal split + density, works on a panning clip
uv run python render.py output/<video-stem>         # annotated.mp4 from the parquet, no re-detect
uv run python render.py output/X --max-dim 1920 --safe-bottom 420 --out short_src.mp4
uv run python short.py 1                            # cut episode 1 -> output/shorts/
uv run python process.py <video> --draw-lines       # draw counting lines + stop box (needs a display)
uv run python process.py Input-videos               # track + analyse a folder (.mp4/.MOV)
uv run python process.py Input-videos --track-only  # parquet only — the zone-free path
uv run python process.py <video> --analyze-only     # re-report from the parquet, ~1 s
uv run python process.py <video> --no-video         # skip annotated.mp4
uv run python verify_api.py <video>                 # dependency gate
```

## Layout

Flat: `process.py` (CLI + `--draw-lines`/`--track-only`), `track.py` (detect/track → parquet),
`analyze.py` (line/queue metrics), `fleet.py` (zone-free metrics), `render.py` (annotated
video), `short.py` (vertical cuts for Shorts), `step0.py` (gate), `test_analyze.py`, `test_eval.py`. Config in `config.yaml`.
`eval/`: hand labels (`labels.json`, `tracks.json`), scorers (`eval.py`, `tracks.py`), tracker
sweep (`sweep.py`) and `results.md`. The tracker in use is `bytetrack_yolo26s.yaml`;
`bytetrack_traffic.yaml` is the YOLO11s one, kept as the sweep baseline.
Results in `output/<video-stem>/`. Source videos live in `Input-videos/` (gitignored, ~500 MB).

## Constraints

- **Never class 0.** `classes: [1, 2, 3, 5, 7]` — bicycle, car, motorcycle, bus, truck. YOLO
  fires on the rider *and* the bike as separate objects; including person double-counts every
  scooter. Rider↔bike association is out of scope, so a rider walking their bike counts once
  (the bike) — that is the known ceiling.
- **`stride: 1`, not 3.** The café validated stride 3 on people who *dwell*. A scooter at
  30 km/h moves roughly its own length between frames at stride 3, IOU between processed frames
  goes to zero, and ByteTrack fragments every track. Re-run the stride experiment with vehicles
  before raising it.
- **No identity resolution.** The café's `resolve_identities()` merges tracks by HSV colour
  signature and was deliberately not ported. Headlights on wet asphalt at night is exactly the
  backlight failure the café repo documented for its `passersby` zone. Counting, not re-ID.
- **Counting lines are two points; the stop box is a polygon.** `MIN_POINTS` in `process.py`
  encodes this. Lines render as open polylines (`len(poly) > 2` decides closure).
- **Crossing detection is post-hoc from the parquet, not `sv.LineZone`.** LineZone only counts
  inside the tracking pass, which would force a full re-track for every threshold tweak and
  destroy the `--analyze-only` loop.
- **A crossing is net, and only through the drawn segment.** `net_crossing()`: passing the
  line's extension does not count, and jitter on the stop bar cancels to at most one.
- **Queue wait is the longest stationary spell**, at least `queue_min_seconds`, so a vehicle
  that waits and then drives off still counts.
- **Zeros are carried, not counted, in `net_crossing()`.** A vehicle that stops exactly on the stop bar
  and retreats must not register a crossing. `test_track_that_touches_the_line_does_not_cross`
  pins it.
- **Class is a per-track majority vote.** `class_id` flickers frame to frame in a dense pack;
  one truck frame on a car must not move a crossing into the truck column.
- **Durations come from `video_time_s`, never row counts.** Thresholds are in seconds so they
  hold at any stride. `test_durations_come_from_video_time_not_row_counts` pins it.
- **Queue travel is normalised by box height.** Perspective shrinks pixel movement up the road;
  without normalisation, distant moving vehicles read as stopped.
- **All four source clips FAIL the gate** (2026-08-22): handheld phone pans, peak drift
  852–9322 px, longest window under 10 px is 1.5–2.5 s. Also 1080×1920, not 4K. Line counting,
  queue waits and the signal cycle all need a re-shoot from a locked-off camera. `fleet.py`
  is what the existing footage still supports.
- **Modal split is a share, never a count, and it is sampled by wherever the camera points.**
  `fleet.py` reports it two ways: occupancy (mean per-frame class proportion, immune to
  fragmentation; not the pooled vehicle-seconds share, which differs by ~4 points on IMG_0655) and by-track (share of vehicles seen). They diverge by design —
  cars dwell in a jam, scooters weave through — so a gap is dwell time, not an error.
  Always read the per-segment range next to the aggregate: on IMG_0650 the motorcycle share
  runs 43% → 19% per 10 s as the queue moves off (the stop line stays in frame; an earlier
  "camera pans off it" reading was wrong), and the aggregate means little.
  Across 0649/0655/0656 the split converges (car 50–51%, motorcycle 38–40%); 0650 is the
  outlier at 63/29 because most of it is filmed after the queue has moved off.
- **`yolo26s.pt` with `end2end: false`** (switched 2026-12-31). The default end-to-end head
  ignores `iou` and finds fewer vehicles here. `detector_args()` passes `end2end` through: the
  first model call fixes which head loads.
- **`agnostic_nms: true`, `iou: 0.5`.** One vehicle often arrived as two boxes. Merging across
  classes took the four clips from 3370 ids to 2659 (YOLO11s, `iou 0.6`); the YOLO26s switch
  with its re-tuned tracker took them to 2074. `eval/` holds the hand labels and the sweep;
  figures elsewhere in this file that predate it (576→354, 3092→1851) are from earlier setups.
- **The scooter share depends on the detector.** Held out, YOLO11s read about 5 points lower than
  YOLO26s (8 on IMG_0650), labelling some visible scooters as cars. Tracking itself was a tie,
  so do not credit the model with better tracking. See `eval/results.md`.
- **Far-field detections are missed.** At 1080 px wide, night, scooters at the stop bar get
  individual boxes while the queue further up the road registers as a handful. Every share
  here is weighted toward the near half of the frame — state it with the number.
- **Do not filter detections by box height to control for distance.** Tried it: scooters are
  physically smaller than cars, so a height threshold removes scooters, not far-away vehicles.
- **Signal cycle needs two cycles of footage.** `signal_cycle()` returns `None` below
  `2 × max_lag` seconds, or when no autocorrelation peak stands out, rather than inventing a period.
- **`conf: 0.05`, and the tracker config is `bytetrack_yolo26s.yaml`.** conf is the gate
  *before* ByteTrack, so a high value kills the low-score association the tracker exists for.
  The four detector settings and the tracker file were tuned together: change one, re-run
  `eval/sweep.py`. `conf`, `track_high_thresh` and `match_thresh: 0.95` sit at the edge of the
  grid, and a dense pack of adjacent scooters is where a loose cap could swap two vehicles.
- **Counts are an upper bound; shares are not.** In a dense pack ByteTrack fragments occluded
  vehicles and a pan re-admits vehicles that already left frame — measured id lifetime on this
  footage is 3–5 s (median on IMG_0649: 0.53 s, 1.67 s after tracker tuning, 2.17 s after
  merging boxes, 3.60 s on YOLO26s) against ~10 s for a
  cleanly held vehicle, and `fleet.py`'s `id_inflation()` still finds 1.00–1.02x more ids than
  vehicles from single-hop re-issues alone.
  `render.py` prints the id lifetime next to its cumulative tally so the overlay carries
  its own caveat. `id_inflation()` is a diagnostic and must never correct a count —
  identity resolution is out of scope, and a heuristic good enough to flag inflation is
  not good enough to produce a number.
  Hand-count a 60 s window against the tool before trusting a count.
- Ultralytics returns boxes in source coordinates. Annotate the full-res frame, *then* resize.
- **Re-render overlays with `render.py`, never by re-tracking.** The parquet holds everything
  the overlay needs, so an overlay change costs a decode pass (~20 s per minute of footage)
  instead of a GPU pass (~2.7x realtime). Write H.264 (`avc1`); `mp4v` is 4x the bitrate.
- Zone/line clicks are captured on a scaled preview — divide by `scale` before storing.
  `zones_check.png` re-renders at full resolution; that image is the check.
- The corrupt-frame recovery loop in `track.py` is codec-level and ported verbatim.
  `MAX_CONSECUTIVE_BAD` must exceed the GOP length.
- **Shorts: `docs/shorts.md` is the playbook.** Geometry, type, pacing, chart style and the
  posting steps, each one learned from a rebuild. The short version: cut at `--max-dim 1920`
  (the source is 1080x1920 and the 1280 default upscales), both HUD panels go top
  (`--totals-corner tr`), text strips live at y≈1330 because YouTube owns the bottom 20%,
  and the clip freezes while a card is on screen.
- Device: `mps` if available, else `cpu`.

## Before trusting any run — the Step 0 gate

1. **Frame drift.** `uv run python step0.py <video>`. More than ~10 px of wander means the
   camera was handheld and a fixed counting line is meaningless. **Not `cv2.phaseCorrelate`** —
   on dense night traffic the moving foreground leaves no dominant global shift, and every
   response came back ~0.00, i.e. the displacement it reports is noise. `step0.py` uses
   ORB + RANSAC affine instead, which throws the moving vehicles out as outliers.
2. **Source resolution.** The first stills that arrived were 665 px wide (a messaging
   re-compress). Dense night scooters are not detectable at that size.

## Out of scope

Speed estimation (needs ground-plane homography + a known reference length), helmet detection,
rider↔bike association, cross-session re-identification.

## Repo

`origin` → `hutuleac/yolo-traffic`. Branch: `main`.
Don't commit binaries — weights, videos, and `output/` are gitignored. Exception: the small
README images and GIFs in `docs/media/` (cut from `output/`, no legible faces or plates).
Commit messages carry no AI attribution.
