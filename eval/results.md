# Detector check: duplicates, and YOLO11s vs YOLO26s

8 frames from the four clips, 109 vehicles (86 scooters), inside a region of interest per frame.
**Labelled by Claude by eye**, from clean frames, before scoring any model on them. A small set:
differences of a few vehicles are ties. The settings were picked on the same frames they are
scored on, so treat the absolute numbers as optimistic.

All rows at `imgsz 1280`, `conf 0.10`, class-agnostic NMS. "Extra" is a second box on a vehicle
already found.

| Setup | Found | Scooters found | Extra boxes | False boxes |
|---|---:|---:|---:|---:|
| YOLO11s, before (`iou 0.7`, per class) | 86 | 63 | 40 | 6 |
| **YOLO11s, `iou 0.6`** (current config) | 84 | 61 | 17 | 6 |
| YOLO11s, `iou 0.5` | 82 | 59 | 9 | 6 |
| YOLO26s, default end-to-end head | 84 | 62 | 18 | 0 |
| YOLO26s, `end2end=False`, `iou 0.6` | 94 | 71 | 12 | 4 |
| YOLO26s, `end2end=False`, `iou 0.7` | 95 | 72 | 23 | 4 |

YOLO26s with the end-to-end head off found 10 more vehicles than the current config, with fewer
extra and false boxes, at about the same time per frame (45–49 ms on MPS). The default has not
been switched yet.

## With the tracker, 30 s each

| Clip | Setup | IDs | Median ID life | Boxes per frame |
|---|---|---:|---:|---:|
| IMG_0656 | YOLO11s | 254 | 2.57 s | 31.2 |
| IMG_0656 | YOLO26s NMS head | 246 | 2.72 s | 30.4 |
| IMG_0649 (from 30 s) | YOLO11s | 239 | 1.80 s | 24.9 |
| IMG_0649 (from 30 s) | YOLO26s NMS head | 256 | 1.38 s | 24.3 |

Mixed: the gain on single frames does not show up here. YOLO26s also drew slightly fewer boxes
per frame across these clips, which the 8 labelled frames would not predict. ByteTrack's
thresholds were tuned on YOLO11s scores and were not re-tuned.

`imgsz 1920` finds a few more vehicles for about twice the time per frame.

Reproduce (the second command needs `yolo26s.pt`, 20 MB, which Ultralytics downloads on first use):

```bash
uv run python eval/eval.py yolo11s.pt
uv run python eval/eval.py yolo26s.pt                # default end-to-end head
uv run python eval/eval.py yolo26s.pt --no-end2end   # NMS head
```
