# Intersection Traffic Analytics

Vehicle detection + tracking on night intersection footage → directional counts by class,
modal split, queue wait, and inferred traffic-signal cycle.

Seeded by copying `track.py` / `process.py` from the café repo (`~/Projects/YOLO`). **The café
`CLAUDE.md` constraints do not apply here** — several are actively false for traffic. Plan:
`docs/plan.md`.

## Stack

Python 3.12 in `.venv`, managed by `uv`. Run everything as `uv run python ...`.

ultralytics (YOLO11 + ByteTrack) · supervision · opencv · pandas + pyarrow · matplotlib · pytest.
`lap` is required by `model.track()` but not declared by ultralytics — it must stay in
`requirements.txt`.

## Commands

```bash
uv run pytest                                       # 6 tests
uv run python process.py <video> --draw-lines       # draw counting lines + stop box (needs a display)
uv run python process.py Input-videos               # track + analyse a folder (.mp4/.MOV)
uv run python process.py <video> --analyze-only     # re-report from the parquet, ~1 s
uv run python process.py <video> --no-video         # skip annotated.mp4
uv run python verify_api.py <video>                 # dependency gate
```

## Layout

Flat: `process.py` (CLI + `--draw-lines`), `track.py` (detect/track → parquet),
`analyze.py` (metrics + report), `test_analyze.py`. Config in `config.yaml`.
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
- **Zeros are carried, not counted, in `_side()`.** A vehicle that stops exactly on the stop bar
  and retreats must not register a crossing. `test_track_that_touches_the_line_does_not_cross`
  pins it.
- **Class is a per-track majority vote.** `class_id` flickers frame to frame in a dense pack;
  one truck frame on a car must not move a crossing into the truck column.
- **Durations come from `video_time_s`, never row counts.** Thresholds are in seconds so they
  hold at any stride. `test_durations_come_from_video_time_not_row_counts` pins it.
- **Queue travel is normalised by box height.** Perspective shrinks pixel movement up the road;
  without normalisation, distant moving vehicles read as stopped.
- **Signal cycle needs two cycles of footage.** `signal_cycle()` returns `None` below
  `2 × max_lag` seconds rather than inventing a period.
- **Counts are an upper bound.** In a dense pack ByteTrack fragments occluded vehicles.
  Hand-count a 60 s window against the tool before trusting a number.
- Ultralytics returns boxes in source coordinates. Annotate the full-res frame, *then* resize.
- Zone/line clicks are captured on a scaled preview — divide by `scale` before storing.
  `zones_check.png` re-renders at full resolution; that image is the check.
- The corrupt-frame recovery loop in `track.py` is codec-level and ported verbatim.
  `MAX_CONSECUTIVE_BAD` must exceed the GOP length.
- Device: `mps` if available, else `cpu`.

## Before trusting any run — the Step 0 gate

1. **Frame drift.** `cv2.phaseCorrelate` between grayscale frame 0 and the last frame. More than
   a few px means the camera was handheld and a fixed counting line is meaningless.
2. **Source resolution.** The first stills that arrived were 665 px wide (a messaging
   re-compress). Dense night scooters are not detectable at that size.

## Out of scope

Speed estimation (needs ground-plane homography + a known reference length), helmet detection,
rider↔bike association, cross-session re-identification.

## Repo

`origin` → `hutuleac/yolo-traffic`. Branch: `main`.
Don't commit binaries — weights, videos, and `output/` are gitignored.
Commit messages carry no AI attribution.
