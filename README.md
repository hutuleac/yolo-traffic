# yolo-traffic

**Who owns the road at a Bangkok intersection? I pointed a phone at one at night and measured it.**

YOLO11 + ByteTrack detect and track every vehicle they can see, write one track table, and
everything else is computed from that table: modal split, density, annotated video, vertical
Shorts. It runs on a laptop.

<p align="center">
  <img src="docs/media/hero.gif" width="560" alt="Night traffic with tracked cars, scooters and trucks, each with an id and a motion trail">
</p>

## What I found

Four handheld clips, about 6 minutes of footage.

| Clip | Length | Cars | Scooters | Trucks | Buses |
|---|---:|---:|---:|---:|---:|
| IMG_0649 | 224 s | 54.0% | 35.1% | 7.1% | 3.5% |
| IMG_0655 | 53 s | 51.3% | 37.0% | 6.7% | 4.4% |
| IMG_0656 | 38 s | 53.7% | 36.1% | 9.9% | 0.3% |
| IMG_0650 ¹ | 51 s | 72.2% | 20.9% | 2.7% | 4.1% |

Figures are the **average share per frame**: what the class mix in a typical frame looks like.
Bicycles make up the remainder (under 1%).

¹ This clip pans away from the stop line, so it describes the camera more than the traffic. Part
of its low scooter share is also the detector: see "Read the numbers honestly".

<p align="center">
  <img src="docs/media/shares.gif" width="400" alt="Animated bar chart of scooter share per clip: 37, 36, 35 and 21 percent">
</p>

Four things I learned building it:

1. **Check the camera before anything else.** All four clips fail my drift gate (852–9322 px of
   wander against a 10 px limit). Counting lines on this footage would have produced
   confident nonsense.
2. **The detector threshold was starving the tracker.** `conf` filters detections *before*
   ByteTrack sees them. Lowering it to 0.10 and tuning the tracker took IMG_0649 from 3092 ids
   to 1851.
3. **A share survives what a count does not.** A lost and re-issued id inflates a count. It
   does not move a per-frame share.
4. **One vehicle was often two boxes.** Merging overlaps across classes took the four clips
   from 3370 ids to 2659. See [`eval/results.md`](eval/results.md) for what it cost.

## What you get

<p align="center">
  <img src="docs/media/overlay.gif" width="360" alt="Full vertical frame with a live per-frame tally and a running summary panel">
</p>

Class-coloured boxes, ids, motion trails, a live tally for the current frame and a running
summary. The overlay is re-drawn from the track table, so changing it needs no re-detection.

![Three annotated frames from three different clips](docs/media/frames.jpg)

`fleet.py` adds the composition over time, per 10 seconds, which is how I tell traffic apart
from camera framing:

![Vehicles in frame over time, stacked by class, and the class share per 10 s segment](docs/media/fleet.png)

## How it works

```mermaid
flowchart LR
    V[video] --> G{step0.py<br/>camera still?}
    V --> T[track.py<br/>YOLO11 + ByteTrack]
    T --> P[(tracks.parquet)]
    P --> F[fleet.py<br/>shares and density]
    P --> R[render.py<br/>annotated video]
    R --> S[short.py<br/>vertical cuts]
    P --> A[analyze.py<br/>counts, queue, signal cycle]
    G -- PASS --> A
```

| Needs a locked-off camera | Works handheld |
|---|---|
| Directional counts by class | Modal split (per frame and by track) |
| Queue wait in a stop box | Split per 10 s segment |
| Traffic-signal cycle | Vehicles in frame over time |

The left column is **unit-tested but not yet validated on real footage**, because none of my
clips pass the gate. That needs a re-shoot from a tripod.

## Quickstart

Python 3.12 and [uv](https://docs.astral.sh/uv/). Developed on macOS with Apple Silicon (MPS),
with a CPU fallback. Put your clips in `Input-videos/` and run from the repo root. The YOLO
weights download on first use.

```bash
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python verify_api.py Input-videos/your-clip.MOV   # dependency check

uv run python step0.py Input-videos/*.MOV                # resolution + camera drift
```

Handheld footage (no lines needed):

```bash
uv run python process.py Input-videos --track-only --no-video
uv run python fleet.py  output/your-clip                 # shares + fleet.png
uv run python render.py output/your-clip                 # annotated.mp4
```

Locked-off camera (gate says PASS):

```bash
uv run python process.py Input-videos/your-clip.MOV --draw-lines --frame-at 30
uv run python process.py Input-videos/your-clip.MOV               # summary.md, metrics.json, charts/
uv run python process.py Input-videos/your-clip.MOV --analyze-only # re-report in seconds
```

`short.py` is my own cutting list for a four-part series, tied to these clips and to macOS
fonts. Treat it as an example. The playbook is in [`docs/shorts.md`](docs/shorts.md).

## Read the numbers honestly

- **Counts are an upper bound.** ByteTrack fragments occluded vehicles and a pan re-admits ones
  that already left. Median id life is 2–3 s here. Short re-issues alone inflate the
  count by at least 1.04–1.09x.
- **The class mix depends on the detector.** On 90 s of held-out footage YOLO11s, used for every
  figure here, reports 28% scooters and YOLO26s about 32%. YOLO11s labels some visible scooters
  as cars, so the scooter shares are likely low. See [`eval/results.md`](eval/results.md).
- **The two splits answer different questions.** On IMG_0649, scooters are 35% of a typical
  frame but 43% of the vehicles seen. Cars sitting longer in the jam can cause that gap, and so
  can scooters losing their ids more often. I have not separated the two.
- **Far-field vehicles are under-detected.** Shares lean toward the near half of the frame.
- **Riders are not counted as people.** Only the bike is detected, otherwise every scooter
  would count twice.
- **No speed, no plates, no re-identification.** Out of scope on purpose.

## Tuning

`config.yaml` holds detection and metric settings, `bytetrack_traffic.yaml` the tracker.
Each non-default value has its reason written next to it.

## Tests

```bash
uv run pytest
```

20 tests, each pinning something that was wrong or nearly wrong: a crossing past the end of a
line, jitter on the stop bar, a queued vehicle that drives off, a drift gate that could not
measure, and more.
