"""Score detectors against hand-labelled centre points. Run from the repo root:

    uv run python eval/eval.py yolo11s.pt yolo26s.pt [--no-end2end]

--no-end2end runs YOLO26 through its NMS head instead of the default end-to-end one.

labels.json holds one point per vehicle inside a region of interest, on 8 frames. Class "x"
marks things to ignore (cut off, unreadable). A box matches a point it contains, one to one.
An unmatched box mostly covering an already matched one is a duplicate, otherwise false.
"""
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

CLASSES = [1, 2, 3, 5, 7]
LABELS = Path(__file__).parent / "labels.json"


def _overlap(a, b):
    """(IoU, share of a that lies inside b)."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return inter / (area(a) + area(b) - inter), inter / area(a)


def score(boxes, points, roi):
    """Return dict(hit, miss, dup, false, scooter_hit, scooters) for one frame."""
    x0, y0, x1, y1 = roi
    boxes = [b for b in boxes
             if x0 <= (b[0] + b[2]) / 2 < x1 and y0 <= (b[1] + b[3]) / 2 < y1]
    real = [p for p in points if p[2] != "x"]
    inside = lambda p, b: b[0] <= p[0] <= b[2] and b[1] <= p[1] <= b[3]
    cost = np.full((len(real), len(boxes)), 1e6)
    for i, p in enumerate(real):
        for j, b in enumerate(boxes):
            if inside(p, b):  # distance to the box centre, relative to the box size
                cost[i, j] = np.hypot((p[0] - (b[0] + b[2]) / 2) / (b[2] - b[0]),
                                      (p[1] - (b[1] + b[3]) / 2) / (b[3] - b[1]))
    rows, cols = linear_sum_assignment(cost)
    pairs = [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 1e6]
    matched = {j for _, j in pairs}
    dup = false = 0
    for j, b in enumerate(boxes):
        if j in matched:
            continue
        overlaps = [_overlap(b, boxes[m]) for m in matched]
        if any(iou > 0.45 or covered > 0.8 for iou, covered in overlaps):
            dup += 1
        elif not any(p[2] == "x" and inside(p, b) for p in points):
            false += 1
    return dict(hit=len(pairs), miss=len(real) - len(pairs), dup=dup, false=false,
                scooter_hit=sum(real[i][2] == "m" for i, _ in pairs),
                scooters=sum(p[2] == "m" for p in real))


def load_frames():
    out = []
    for item in json.loads(LABELS.read_text()).values():
        path = next(Path("Input-videos").glob(item["video"] + ".*"), None)
        if path is None:
            raise SystemExit(f"no Input-videos/{item['video']}.*")
        cap = cv2.VideoCapture(str(path))
        cap.set(cv2.CAP_PROP_POS_FRAMES, item["frame"])
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise SystemExit(f"cannot read frame {item['frame']} of {path}")
        out.append((frame, item))
    return out


def evaluate(model, frames, **kw):
    total, t0 = {}, time.time()
    for frame, item in frames:
        r = model.predict(frame, classes=CLASSES, verbose=False, **kw)[0]
        for k, v in score(r.boxes.xyxy.cpu().numpy(), item["points"], item["roi"]).items():
            total[k] = total.get(k, 0) + v
    total["ms"] = round(1000 * (time.time() - t0) / len(frames))
    return total


def main(args):
    weights = [a for a in args if a != "--no-end2end"]
    head = {"end2end": False} if "--no-end2end" in args else {}
    import torch
    from ultralytics import YOLO

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    frames = load_frames()
    print("model     imgsz conf  overlap      found  scooters  dup false   ms")
    for w in weights:
        model = YOLO(w)
        # warm up before timing. The first call fixes which head is loaded, so it needs **head too
        model.predict(frames[0][0], device=dev, verbose=False, **head)
        for imgsz in (1280, 1920):
            for conf in (0.05, 0.10, 0.15, 0.25):
                for name, ag, iou in (("default", False, 0.7), ("agn 0.7", True, 0.7),
                                      ("agn 0.6", True, 0.6), ("agn 0.5", True, 0.5)):
                    t = evaluate(model, frames, imgsz=imgsz, conf=conf, agnostic_nms=ag,
                                 iou=iou, device=dev, **head)
                    print(f"{Path(w).stem:<9} {imgsz:>5} {conf:.2f}  {name:<10} "
                          f"{t['hit']:>3}/{t['hit'] + t['miss']:<3} "
                          f"{t['scooter_hit']:>3}/{t['scooters']:<3} "
                          f"{t['dup']:>4} {t['false']:>5} {t['ms']:>4}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
