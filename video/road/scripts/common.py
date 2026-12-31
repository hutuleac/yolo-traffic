"""Shared by every film: blur heads and plates, draw the tracks, encode a stretch of a clip.

The segmentation model is used for artwork and for finding heads, never for a count.
"""
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
BGR = {1: (232, 241, 244), 2: (157, 92, 255), 3: (0, 196, 255), 5: (255, 167, 59), 7: (125, 195, 24)}
NAME = {1: "bicycle", 2: "car", 3: "scooter", 5: "bus", 7: "truck"}
_seg = None


def tracks(clip):
    d = pd.read_parquet(ROOT / f"output/IMG_{clip}/tracks.parquet")
    return d.assign(area=(d.x2 - d.x1) * (d.y2 - d.y1))


def capture(clip, frame=0):
    cap = cv2.VideoCapture(str(ROOT / f"Input-videos/IMG_{clip}.MOV"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    return cap


def segment(frame):
    global _seg
    _seg = _seg or YOLO(str(ROOT / "yolo26s-seg.pt"))
    r = _seg.predict(frame, imgsz=1920, conf=0.05, retina_masks=True, verbose=False, device="mps")[0]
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
        if r.class_id in (2, 5, 7) and w > 80:  # plate: low and central on a near vehicle
            pixelate(out, r.x1 + w * .27, r.y1 + h * .64, r.x1 + w * .73, r.y1 + h * .97)
    return out


def writer(path, w=1080, h=1920):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
         "-r", "30", "-i", "-", "-c:v", "libx264", "-crf", "18", "-g", "15", "-pix_fmt", "yuv420p",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
         "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def draw(frame, rows, trails, style):
    """Boxes and trails. `style(class_id)` gives (colour, thickness, fill_alpha, label, trail)."""
    for r in rows.itertuples():
        colour, thick, fill, label, trail = style(r.class_id)
        a, b = (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2))
        points = trails.setdefault(r.track_id, [])
        points.append(((a[0] + b[0]) // 2, b[1]))
        del points[:-trail or len(points)]
        if fill:
            patch = frame.copy()
            cv2.rectangle(patch, a, b, colour, -1)
            cv2.addWeighted(patch, fill, frame, 1 - fill, 0, frame)
        cv2.rectangle(frame, a, b, colour, thick, cv2.LINE_AA)
        if trail and len(points) > 1:
            cv2.polylines(frame, [np.array(points, np.int32)], False, colour, thick, cv2.LINE_AA)
        if label and r.x2 - r.x1 > 34:
            text = f"{NAME[r.class_id]} {r.track_id}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, .6, 1)
            cv2.rectangle(frame, (a[0], a[1] - th - 10), (a[0] + tw + 10, a[1]), colour, -1)
            cv2.putText(frame, text, (a[0] + 5, a[1] - 6), cv2.FONT_HERSHEY_DUPLEX, .6, (20, 20, 20), 1,
                        cv2.LINE_AA)


def stats(rows):
    n = len(rows)
    area = rows.area.sum()
    return dict(n=n, scooters=int((rows.class_id == 3).sum()), cars=int((rows.class_id == 2).sum()),
                trucks=int((rows.class_id == 7).sum()),
                scooter_share=float((rows.class_id == 3).mean() * 100) if n else 0.0,
                truck_area=float(rows.area[rows.class_id == 7].sum() / area * 100) if n else 0.0)


def render(clip, f0, f1, style, path, crop=None, slow=1):
    """Frames f0..f1 of a clip, anonymised and drawn, to `path`. Returns one stats dict per
    written frame. `crop` is (top, height); `slow` repeats each frame."""
    data, cap = tracks(clip), capture(clip, max(0, f0 - 30))
    start = max(0, f0 - 30)  # a second of run-up so the trails exist from the first frame
    frames = [cap.read()[1] for _ in range(f1 - start)]
    people = [[b for c, b, _ in segment(f) if c == 0] for f in frames]
    top, height = crop or (0, 1920)
    enc, trails, out = writer(path, 1080, height), {}, []
    for i, frame in enumerate(frames):
        rows = data[data.frame_idx == start + i]
        clean = anonymise(frame, rows, sum(people[max(0, i - 4):i + 5], []))
        draw(clean, rows, trails, style)
        if start + i >= f0:
            for _ in range(slow):
                enc.stdin.write(clean[top:top + height].tobytes())
                out.append(stats(rows))
    enc.stdin.close()
    enc.wait()
    return out
