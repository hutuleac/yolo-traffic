# yolo-traffic

Vehicle analytics on intersection CCTV/phone footage. YOLO11 + ByteTrack → a track table →
metrics that answer what a traffic survey actually asks.

Metrics come in two families, and which one you get is decided by the camera, not by you.

**Needs a locked-off camera** (`analyze.py`, via `process.py`):

| Metric | What it tells you |
|---|---|
| Directional counts by class | Cars / motorbikes / trucks / buses crossing each line, split by direction |
| Queue wait | Median and p90 seconds a vehicle sits stationary in the stop box |
| Signal cycle | Traffic-light period, inferred from the autocorrelation of the crossing rate |

**Works on a handheld, panning clip** (`fleet.py`) — every figure is a *share* of what is
visible, so a moving camera changes the sample but not the arithmetic:

| Metric | What it tells you |
|---|---|
| Modal split, two ways | Share of vehicle-seconds (occupancy) and share of vehicles seen (by track) |
| Per-segment split | The same split per 10 s, which is how you tell traffic from framing |
| Density | Vehicles in frame over time, by class |

Plus `render.py` (an annotated video with class-coloured boxes, IDs, motion trails, a live
per-frame tally and a running summary panel) and `short.py` (a vertical 1080x1920 cut with text
cards and an animated chart outro, for Shorts/Reels).

## Install

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python verify_api.py          # dependency gate
```

## Use

```bash
# 0. THE GATE. Resolution + camera drift. Do this before anything else.
uv run python step0.py Input-videos/*.MOV
```

If the gate says PASS, the fixed-frame pipeline is available:

```bash
# 1. draw two counting lines (2 clicks each) and the stop box (polygon) on a frame
uv run python process.py Input-videos/IMG_0650.MOV --draw-lines --frame-at 30
#    → check output/IMG_0650/zones_check.png before going further

# 2. track + analyse (a file, or a folder of .mp4/.MOV)
uv run python process.py Input-videos

# 3. re-report after tweaking a threshold — reads the parquet, ~1 s
uv run python process.py Input-videos/IMG_0650.MOV --analyze-only
```

If the gate says FAIL — or you just want the shares — track once, then work from the parquet:

```bash
uv run python process.py Input-videos --track-only --no-video   # parquet only, no lines needed
uv run python fleet.py  output/IMG_0649    # modal split, per-segment split, density chart
uv run python render.py output/IMG_0649    # annotated.mp4, no re-detection
```

Output lands in `output/<video-stem>/`: `tracks.parquet`, `fleet.png`, `annotated.mp4`, and —
from the fixed-frame path — `metrics.json`, `summary.md`, `charts/`.

**Re-render overlays with `render.py`, never by re-tracking.** The parquet holds everything the
overlay needs, so a change to the drawing costs a decode pass (~20 s per minute of footage)
instead of a GPU pass (~2.7× realtime).

Cutting Shorts from the output: `docs/shorts.md`.

## Tuning

`config.yaml` plus `bytetrack_traffic.yaml` for the tracker. The knobs that matter: `conf`
(0.10 — it gates what reaches ByteTrack, see CLAUDE.md), `stride` (leave at 1 —
see CLAUDE.md), `min_track_seconds`, `queue_max_travel`, `cycle_lag_range`.

## Reading the numbers honestly

**The camera must be locked off — and the four clips in hand are not.** A fixed counting line on
a drifting handheld frame counts nothing. `step0.py` measures it: all four source clips fail with
852–9322 px of peak drift and no window longer than 2.5 s under 10 px. Line counts, queue waits
and the signal cycle need a re-shoot; `fleet.py` is what handheld footage still supports.

**Do not use `cv2.phaseCorrelate` to measure drift on this footage.** Dense moving traffic leaves
no dominant global shift — every response came back ~0.00, meaning the displacement it reports is
noise that happens to look like an answer. `step0.py` uses ORB + RANSAC affine, which throws the
moving vehicles out as outliers.

**Counts are an upper bound; shares are not.** In a dense scooter pack ByteTrack fragments
occluded vehicles, and a pan re-admits vehicles that already left frame — average id lifetime on
this footage is ~1.8 s where a cleanly-held vehicle would live ~10 s, and `fleet.py` reports
`id churn`: on IMG_0649, 164 of 1851 ids are a vehicle the tracker had already seen half a second
earlier — at least 1.10x inflation before counting occlusions longer than that. Tuning the
tracker (`bytetrack_traffic.yaml`, `conf: 0.10`) cut ids by ~38% and quadrupled median id life;
what remains is the floor, not something to tune away. That is why the video
overlay labels its cumulative count "upper bound" and prints the id lifetime next to it. Per-frame
shares are immune to both effects, which is why the headline metric is a share.

**Occupancy and by-track split answer different questions.** Cars 53% / scooters 36% by
vehicle-seconds, but 49% / 45% by vehicles seen. Cars dwell in the jam; scooters weave through.
The gap is dwell time, not an error.

**Read the per-segment range next to any aggregate.** On IMG_0650 the motorcycle share falls
35% → 7% as the camera pans off the stop line, so its aggregate describes the camera, not the
traffic. Across the three clips that pan more evenly the split converges: car 50–53%,
motorcycle 36–38%.

**Far-field detections are missed.** At 1080 px wide, at night, scooters at the stop bar get
individual boxes while the queue further up the road registers as a handful. Every share is
weighted toward the near half of the frame.

**Person is never detected.** YOLO fires on the rider and the bike separately; only the bike is
counted. A rider walking beside their bike is one vehicle, not two — and not zero.

## Tests

```bash
uv run pytest
```

Ten tests, each pinning one thing that was wrong or nearly wrong: crossing direction, a track
that touches the line without crossing, majority-vote class, queue wait excluding moving
vehicles, cycle recovery from a planted period, stride-independence of durations, the
stable-window scan ignoring a slow pan, occupancy immunity to a fragmented track,
`min_track_seconds` staying out of the occupancy share, and id-reissue detection.

## Lineage

Seeded from a café people-analytics repo (`hutuleac/yolo-vlad`) by copying the tracking and CLI
layers. The analytics layer is new — dwell/role/identity logic does not transfer to traffic, and
colour-signature re-identification dies under headlight glare on wet asphalt.
