# yolo-traffic

Vehicle analytics on intersection CCTV/phone footage. YOLO11 + ByteTrack → a track table →
four metrics that answer what a traffic survey actually asks.

| Metric | What it tells you |
|---|---|
| Directional counts by class | Cars / motorbikes / trucks / buses crossing each line, split by direction |
| Modal split | Share of the flow that is two-wheelers vs cars vs heavy vehicles |
| Queue wait | Median and p90 seconds a vehicle sits stationary in the stop box |
| Signal cycle | Traffic-light period, inferred from the autocorrelation of the crossing rate |

Plus an annotated video with boxes, IDs and trails.

## Install

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python verify_api.py          # dependency gate
```

## Use

```bash
# 1. draw two counting lines (2 clicks each) and the stop box (polygon) on a frame
uv run python process.py Input-videos/IMG_0650.MOV --draw-lines --frame-at 30
#    → check output/IMG_0650/zones_check.png before going further

# 2. track + analyse (a file, or a folder of .mp4/.MOV)
uv run python process.py Input-videos

# 3. re-report after tweaking a threshold — reads the parquet, ~1 s
uv run python process.py Input-videos/IMG_0650.MOV --analyze-only

# skip the ~50 MB/2 min annotated.mp4 on long recordings
uv run python process.py Input-videos --no-video
```

Output lands in `output/<video-stem>/`: `tracks.parquet`, `metrics.json`, `summary.md`,
`annotated.mp4`, `charts/`.

## Tuning

`config.yaml`. The knobs that matter: `conf` (lower for night footage), `stride` (leave at 1 —
see CLAUDE.md), `min_track_seconds`, `queue_max_travel`, `cycle_lag_range`.

## Reading the numbers honestly

**Counts are an upper bound.** In a dense scooter pack ByteTrack fragments occluded vehicles, so
one bike can become two tracks. Hand-count a 60 s window from `annotated.mp4` against the tool's
figure for that window; within ~10% is the bar. Worse means occlusion is eating the pack — move
the counting line closer to the camera.

**The camera must be locked off.** A fixed counting line on a drifting handheld frame counts
nothing. Check frame drift before the first real run (see CLAUDE.md, "Step 0 gate").

**Person is never detected.** YOLO fires on the rider and the bike separately; only the bike is
counted. A rider walking beside their bike is one vehicle, not two — and not zero.

## Tests

```bash
uv run pytest
```

Six tests, each pinning one thing that was wrong or nearly wrong: crossing direction, a track
that touches the line without crossing, majority-vote class, queue wait excluding moving
vehicles, cycle recovery from a planted period, and stride-independence of durations.

## Lineage

Seeded from a café people-analytics repo (`hutuleac/yolo-vlad`) by copying the tracking and CLI
layers. The analytics layer is new — dwell/role/identity logic does not transfer to traffic, and
colour-signature re-identification dies under headlight glare on wet asphalt.
