"""Build the film's assets from the source clip and the track table.

    uv run python video/road/scripts/prep.py        # from the repo root

Writes assets/street.mp4 (4 s ending on the freeze frame), assets/plate.jpg (that frame),
assets/cut/*.png (one silhouette per vehicle) and data.js (every number on screen).
Riders' heads and number plates are blurred in all of them. The segmentation model is used for
artwork only, never for a count.
"""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

import pandas as pd

import common
from common import ROOT, anonymise, segment

sys.path.insert(0, str(ROOT))
import fleet  # noqa: E402
OUT = Path(__file__).resolve().parents[1]
CLIP, FREEZE, LEAD = "IMG_0649", 5058, 120
NAMES = {1: "bicycle", 2: "car", 3: "scooter", 5: "bus", 7: "truck"}

tracks = common.tracks("0649")


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    (OUT / "assets/cut").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / f"Input-videos/{CLIP}.MOV"))
    enc = common.writer(OUT / "assets/street.mp4")
    cap.set(cv2.CAP_PROP_POS_FRAMES, FREEZE - LEAD)
    frames, people = [], []
    for f in range(FREEZE - LEAD, FREEZE + 1):
        frames.append(cap.read()[1])
        found = segment(frames[-1])  # the last one, the freeze frame, is used below
        people.append([b for c, b, _ in found if c == 0])
    for i, frame in enumerate(frames):
        rows = tracks[tracks.frame_idx == FREEZE - LEAD + i]
        last = anonymise(frame, rows, sum(people[max(0, i - 4):i + 5], []))
        enc.stdin.write(last.tobytes())
    rows = tracks[tracks.frame_idx == FREEZE]
    enc.stdin.close()
    enc.wait()
    # the plate is decoded from the video itself, so the freeze cannot shift colour
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-sseof", "-0.05", "-i", str(OUT / "assets/street.mp4"),
                    "-update", "1", "-q:v", "2", str(OUT / "assets/plate.jpg")], check=True)

    vehicles, masked = [], 0
    for n, r in enumerate(rows.sort_values("y2").itertuples()):
        box = (r.x1, r.y1, r.x2, r.y2)
        mask = np.zeros(last.shape[:2], bool)
        best = max((s for s in found if s[0] != 0), key=lambda s: iou(s[1], box), default=None)
        if best is not None and iou(best[1], box) > .45:
            mask |= best[2]
        if r.class_id in (1, 3):  # the rider belongs to the picture of a scooter
            for c, (px1, py1, px2, py2), m in found:
                cx = (px1 + px2) / 2
                if c == 0 and r.x1 - 6 < cx < r.x2 + 6 and r.y1 < py2 < r.y2 + 8:
                    mask |= m
        x1, y1 = int(max(0, r.x1 - 3)), int(max(0, r.y1 - (r.y2 - r.y1) * .8 if r.class_id == 3 else r.y1 - 3))
        x2, y2 = int(min(1080, r.x2 + 3)), int(min(1920, r.y2 + 3))
        crop = mask[y1:y2, x1:x2]
        if crop.sum() > .3 * (r.x2 - r.x1) * (r.y2 - r.y1):
            alpha = cv2.GaussianBlur(crop.astype(np.uint8) * 255, (0, 0), .8)
            masked += 1
        else:  # no usable silhouette: a rounded crop of the box
            x1, y1 = int(r.x1), int(r.y1)
            x2, y2 = int(r.x2), int(r.y2)
            w, h, k = x2 - x1, y2 - y1, int(min(x2 - x1, y2 - y1) * .3)
            alpha = np.zeros((h, w), np.uint8)
            cv2.rectangle(alpha, (k, 0), (w - k, h), 255, -1)
            cv2.rectangle(alpha, (0, k), (w, h - k), 255, -1)
            for cx, cy in ((k, k), (w - k, k), (k, h - k), (w - k, h - k)):
                cv2.circle(alpha, (cx, cy), k, 255, -1)
        ys, xs = np.nonzero(alpha > 20)
        x1, x2, y1, y2 = x1 + xs.min(), x1 + xs.max() + 1, y1 + ys.min(), y1 + ys.max() + 1
        alpha = alpha[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        cv2.imwrite(str(OUT / f"assets/cut/{n:02d}.png"), np.dstack([last[y1:y2, x1:x2], alpha]))
        vehicles.append(dict(n=n, cls=NAMES[r.class_id], x=int(x1), y=int(y1), w=int(x2 - x1), h=int(y2 - y1),
                             box=[round(v) for v in box]))

    # the live opening, with the tracking on it; the freeze then shows the clean frame
    common.render("0649", FREEZE - LEAD, FREEZE + 1, lambda c: (common.BGR[c], 3, 0, False, 24),
                  OUT / "assets/street_tracked.mp4")

    # the same clip of another night spot from two sides of the footbridge, for the camera stop
    other = common.tracks("0655")
    views = []
    for i, (still_at, (a, b)) in enumerate(((150, (0, 8)), (930, (29.2, 31.6)))):
        frame = common.capture("0655", still_at).read()[1]
        still = anonymise(frame, other[other.frame_idx == still_at],
                          [box for c, box, _ in segment(frame) if c == 0])
        cv2.imwrite(str(OUT / f"assets/still{i}.jpg"), cv2.resize(still, (480, 854), interpolation=cv2.INTER_AREA))
        part = other[(other.video_time_s >= a) & (other.video_time_s < b)]
        views.append(round(float(part.groupby("frame_idx").class_id.apply(lambda c: (c == 3).mean()).mean()) * 100))

    d = tracks.assign(area=(tracks.x2 - tracks.x1) * (tracks.y2 - tracks.y1))
    count = fleet.frame_shares(d).mean()
    area = d.pivot_table(index="frame_idx", columns="class_id", values="area", aggfunc="sum").fillna(0)
    area = area.div(area.sum(axis=1), axis=0).mean()
    data = dict(
        vehicles=vehicles,
        share={NAMES[k]: round(float(v) * 100, 1) for k, v in count.items()},
        area={NAMES[k]: round(float(v) * 100, 1) for k, v in area.items()},
        seconds=round(float(d.video_time_s.max())),
        boxes=len(d),
        views=views,
    )
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    print(f"{len(vehicles)} vehicles, {masked} with a real silhouette")
    print({k: v for k, v in data.items() if k != "vehicles"})


if __name__ == "__main__":
    main()
