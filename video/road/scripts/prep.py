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
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import fleet  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
CLIP, FREEZE, LEAD = "IMG_0649", 5058, 120
NAMES = {1: "bicycle", 2: "car", 3: "scooter", 5: "bus", 7: "truck"}

tracks = pd.read_parquet(ROOT / f"output/{CLIP}/tracks.parquet")
seg = YOLO(str(ROOT / "yolo26s-seg.pt"))


def segment(frame):
    r = seg.predict(frame, imgsz=1920, conf=0.05, retina_masks=True, verbose=False, device="mps")[0]
    if r.masks is None:
        return []
    return [(int(c), b, m > 0.5) for c, b, m in zip(r.boxes.cls.int().tolist(),
                                                     r.boxes.xyxy.cpu().numpy(),
                                                     r.masks.data.cpu().numpy())]


def pixelate(img, x1, y1, x2, y2):
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(img.shape[1], int(x2)), min(img.shape[0], int(y2))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return
    roi = img[y1:y2, x1:x2]
    small = cv2.resize(roi, (3, 3), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (x2 - x1, y2 - y1)), (0, 0), 3)


def anonymise(frame, rows, people):
    """Blur heads and plates. `people` holds person boxes from this and neighbouring frames,
    so a head does not reappear when one frame's detection drops out."""
    out = frame.copy()
    for x1, y1, x2, y2 in people:  # the head is the top of the box
        w, h = x2 - x1, y2 - y1
        pixelate(out, x1 + w * .18, y1 - 2, x2 - w * .18, y1 + min(h * .24, w * .7))
    for r in rows.itertuples():
        w, h = r.x2 - r.x1, r.y2 - r.y1
        if r.class_id in (1, 3) and not any(r.x1 < (a + c) / 2 < r.x2 and r.y1 < d < r.y2 + 8
                                            for a, b, c, d in people):  # rider the model missed
            pixelate(out, r.x1 + w * .2, r.y1 - h * .3, r.x2 - w * .2, r.y1 + h * .08)
        if r.class_id in (2, 5, 7) and w > 90:  # plate: low and central on a near vehicle
            pixelate(out, r.x1 + w * .27, r.y1 + h * .64, r.x1 + w * .73, r.y1 + h * .97)
    return out


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0, x2 - x1) * max(0, y2 - y1)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    (OUT / "assets/cut").mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(ROOT / f"Input-videos/{CLIP}.MOV"))
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1080x1920",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "17", "-g", "15", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-movflags", "+faststart", str(OUT / "assets/street.mp4")], stdin=subprocess.PIPE)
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

    # three moments of the panning clip, for the camera stop
    pan_tracks = pd.read_parquet(ROOT / "output/IMG_0650/tracks.parquet")
    cap = cv2.VideoCapture(str(ROOT / "Input-videos/IMG_0650.MOV"))
    for i, f in enumerate((150, 750, 1350)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        frame = cap.read()[1]
        still = anonymise(frame, pan_tracks[pan_tracks.frame_idx == f],
                          [b for c, b, _ in segment(frame) if c == 0])
        cv2.imwrite(str(OUT / f"assets/pan{i}.jpg"), cv2.resize(still, (480, 854), interpolation=cv2.INTER_AREA))

    d = tracks.assign(area=(tracks.x2 - tracks.x1) * (tracks.y2 - tracks.y1))
    count = fleet.frame_shares(d).mean()
    area = d.pivot_table(index="frame_idx", columns="class_id", values="area", aggfunc="sum").fillna(0)
    area = area.div(area.sum(axis=1), axis=0).mean()
    pan = pd.read_parquet(ROOT / "output/IMG_0650/tracks.parquet")
    pan_seg = fleet.frame_shares(pan)
    pan_seg = pan_seg.groupby((pan_seg.index // 10).astype(int))[3].mean()  # index is seconds
    data = dict(
        vehicles=vehicles,
        share={NAMES[k]: round(float(v) * 100, 1) for k, v in count.items()},
        area={NAMES[k]: round(float(v) * 100, 1) for k, v in area.items()},
        seconds=round(float(d.video_time_s.max())),
        boxes=len(d),
        pan=[round(float(v) * 100) for v in pan_seg],
    )
    (OUT / "data.json").write_text(json.dumps(data, indent=1))
    print(f"{len(vehicles)} vehicles, {masked} with a real silhouette")
    print({k: v for k, v in data.items() if k != "vehicles"})


if __name__ == "__main__":
    main()
