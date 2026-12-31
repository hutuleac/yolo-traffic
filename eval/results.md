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
| **YOLO11s, `iou 0.6`** (current config) | 86 | 63 | 18 | 3 |
| YOLO11s, `iou 0.5` | 84 | 61 | 10 | 3 |
| YOLO26s, default end-to-end head | 85 | 63 | 17 | 0 |
| YOLO26s, `end2end=False`, `iou 0.6` | 95 | 72 | 11 | 4 |
| YOLO26s, `end2end=False`, `iou 0.5` | 95 | 72 | 4 | 4 |

On these frames YOLO26s with the end-to-end head off found 9 more vehicles than the current
config, with fewer extra boxes and one more false one. The default has not been switched.

At `imgsz 1920`, `iou 0.6`: YOLO11s goes from 86 to 92 found (false boxes 3 to 11), YOLO26s with
the NMS head from 95 to 97 (false boxes 4 to 7), at two to three times the time per frame.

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

Reproduce (the second command needs `yolo26s.pt`, 20 MB, which Ultralytics downloads on first use):

```bash
uv run python eval/eval.py yolo11s.pt
uv run python eval/eval.py yolo26s.pt                # default end-to-end head
uv run python eval/eval.py yolo26s.pt --no-end2end   # NMS head
```
