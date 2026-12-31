# Detector check: duplicates, and YOLO11s vs YOLO26s

8 frames from the four clips, 109 vehicles (86 scooters), inside a region of interest per frame.
**Labelled by Claude by eye**, from clean frames. One of these frames (IMG_0655) had already been
seen with YOLO11s boxes on it. After a first scoring run the labels were corrected while looking
at YOLO11s boxes (two scooters counted twice, two missed, two points misplaced), which if
anything favours YOLO11s. The settings were picked on the frames they are scored on, so treat the
absolute numbers as optimistic, and differences of a few vehicles as ties.

**Scope:** the regions cover mostly the near part of the frame. The far field and much of the
packed stop line are left out, which is where merging boxes is most likely to delete real
scooters and where a larger input should help most. This check tests neither.

All rows at `imgsz 1280`, `conf 0.10`, class-agnostic NMS unless noted. "Extra" is a second box
on a vehicle already found.

| Setup | Found | Scooters found | Extra boxes | False boxes |
|---|---:|---:|---:|---:|
| YOLO11s, before (`iou 0.7`, per class) | 87 | 64 | 41 | 3 |
| **YOLO11s, `iou 0.6`** (config at the time) | 86 | 63 | 18 | 3 |
| YOLO11s, `iou 0.5` | 84 | 61 | 10 | 3 |
| YOLO26s, default end-to-end head | 85 | 63 | 17 | 0 |
| YOLO26s, `end2end=False`, `iou 0.6` | 95 | 72 | 11 | 4 |
| YOLO26s, `end2end=False`, `iou 0.5` | 95 | 72 | 4 | 4 |

On these frames YOLO26s with the end-to-end head off found 9 more vehicles than the current
config, with fewer extra boxes and one more false one. The default was switched to this head at
`iou 0.5` on 2026-12-31; "current" below means the YOLO11s setup it replaced.

At `imgsz 1920`, `iou 0.6`: YOLO11s goes from 86 to 92 found (false boxes 3 to 11), YOLO26s with
the NMS head from 95 to 97 (false boxes 4 to 7), at two to three times the time per frame.

## With the tracker, both detectors re-tuned

**Truth set:** four 4 s windows, 34 vehicles (mostly scooters), one point every 15 frames, 196
points. Followed by eye by Claude from clean frames, drawn back and corrected before scoring.
Windows A (IMG_0656) and B (IMG_0649) were used for tuning. C (IMG_0655) and D (IMG_0650) were
held out, along with a stretch of IMG_0649 with no labels.

**Sweep:** 216 ByteTrack settings per detector over cached boxes (`eval/sweep.py`), with the
selection rule fixed beforehand. The replay reproduces live tracking exactly (254 and 239 ids).

Held-out results. "Covered" is labelled points with a tracked box. 16 ids for 16 vehicles would
mean no track was ever split. No setting below merged two labelled vehicles here.

| Setup | Covered | IDs for 16 vehicles | All IDs, 90 s | Median ID life | Scooter share |
|---|---:|---:|---:|---:|---:|
| YOLO11s, current | 73/84 | 19 | 661 | 2.30 s | 27.5% |
| **YOLO11s, re-tuned** | **81/84** | 17 | 516 | 3.40 s | 27.7% |
| YOLO26s `iou 0.5`, current tracker | 79/84 | 17 | 618 | 2.33 s | 31.6% |
| YOLO26s `iou 0.5`, re-tuned | 80/84 | 17 | 535 | 3.60 s | 32.6% |
| YOLO26s `iou 0.6`, re-tuned | 78/84 | 17 | 510 | 3.43 s | 31.1% |

**Verdict: tracking is a tie, class mix favours YOLO26s.** Once both are tuned, YOLO26s does not
cover more. The larger tracking gain is re-tuning the tracker for YOLO11s. Applied since: YOLO26s
`iou 0.5` with its re-tuned tracker, for the class mix. On the four full clips that took ids from
2659 to 2074, a figure that mixes the detector and tracker changes.

Two follow-up checks:

- **Extra boxes are not the price of the re-tune.** On the tracked output at four labelled frames
  (36 vehicles): YOLO11s current found 31 with 1 extra and 1 false box, re-tuned 32 with 2 and 1.
  YOLO26s current found 33 with none, re-tuned 34 with none.
- **YOLO11s gets some scooters wrong.** On IMG_0650 frames where the two scooter shares differ
  most, YOLO11s labels clearly visible scooters as cars or a bicycle, or has no box for them, and
  YOLO26s boxes them as motorcycles. The frames were picked for disagreement in that direction,
  so this shows the failure exists, not how often it happens. On the four labelled frames the
  right class was given to 30 of 32 matched vehicles (YOLO11s) and 33 of 34 (YOLO26s).

| Setting | YOLO11s, before | Re-tuned YOLO11s | Re-tuned YOLO26s (`iou 0.5`), in use |
|---|---:|---:|---:|
| `conf` and `track_low_thresh` | 0.10 | 0.05 | 0.05 |
| `track_high_thresh` | 0.25 | 0.15 | 0.15 |
| `new_track_thresh` | 0.25 | 0.35 | 0.35 |
| `match_thresh` | 0.9 | 0.95 | 0.95 |
| `fuse_score` | on | on | off |

Limits:

- 84 held-out points from two windows: a gap of one or two points is a tie.
- `conf`, `track_high_thresh` and `match_thresh` were picked at the edge of the grid, so the best
  values may lie beyond it. A looser `match_thresh` also raises the risk of swapping neighbours,
  which a truth set this small can miss.
- On the tuning window with a hard pan, every setup merged two or three vehicles.
- **The class mix depends on the detector.** Held out, YOLO11s reports 27.5-27.7% scooters and
  YOLO26s 31-33%. On IMG_0650 alone it is 18.5% against about 27%.
- Frames from the held-out clips were used earlier to choose `iou`, so they are held out for the
  tracker settings only.

Reproduce (the second command needs `yolo26s.pt`, 20 MB, which Ultralytics downloads on first use):

```bash
uv run python eval/eval.py yolo11s.pt
uv run python eval/eval.py yolo26s.pt                # default end-to-end head
uv run python eval/eval.py yolo26s.pt --no-end2end   # NMS head
uv run python eval/sweep.py /tmp/det-cache           # tracker sweep; detects once, then replays
```
