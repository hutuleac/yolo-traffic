"""Annotated video from an existing tracks.parquet — boxes, class-coloured paths, live tally.

    uv run python render.py output/IMG_0649 [output/... ]

Re-renders without re-detecting, so the overlay can be changed for the cost of a decode
pass instead of a GPU pass. track.py writes its own annotated.mp4 during tracking; this
is the version to use once the parquet exists.
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import supervision as sv

MAX_DIM = 1280          # the source is 1080x1920; anything larger is upscaling
TRACE_FRAMES = 45       # ~1.5 s of path at 30 fps
NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


PAD, LINE, FONT = 14, 26, cv2.FONT_HERSHEY_SIMPLEX
SCALE, CHAR_W = 0.62, 13   # CHAR_W tracks SCALE: the panel sizes itself off the text length
SCRIM = 0.55               # multiplier on what is behind the panel; higher = more transparent


def _panel(canvas, lines, corner, safe_bottom=0):
    """Darkened text block. corner is "tl", "tr" or "br"; it sizes itself to the text.
    safe_bottom lifts a bottom panel clear of a platform's UI overlay (YouTube Shorts
    puts its buttons over roughly the bottom fifth of the frame)."""
    w = PAD * 2 + max(len(s) for s in lines) * CHAR_W
    h = PAD * 2 + LINE * len(lines)
    H, W = canvas.shape[:2]
    x, y = {"tl": (10, 10), "tr": (W - w - 10, 10)}.get(
        corner, (W - w - 10, H - h - 10 - safe_bottom))
    canvas[y:y + h, x:x + w] = (canvas[y:y + h, x:x + w] * SCRIM).astype(np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(canvas, s, (x + PAD, y + PAD + LINE * (i + 1) - 8), FONT, SCALE,
                    (255, 255, 255), 2, cv2.LINE_AA)


def _live(canvas, t, per_class):
    """Top left: what is in this frame right now."""
    lines = [f"t = {t:5.1f}s", f"in frame: {sum(per_class.values()):d}"]
    lines += [f"  {NAMES.get(c, c):<11}{n:>4}" for c, n in
              sorted(per_class.items(), key=lambda kv: -kv[1])]
    _panel(canvas, lines, "tl")


def _totals(canvas, tally, fps, safe_bottom=0, corner="br"):
    """Bottom right: the running summary. Every cumulative count is an upper bound — the
    camera pans, so a vehicle that leaves and re-enters is counted twice, on top of
    ByteTrack fragmentation in the pack. Shares are not: they are per-frame proportions."""
    seen, share_sum, n, peak, det_sum = (tally[k] for k in
                                         ("seen", "share_sum", "frames", "peak", "dets"))
    total = sum(seen.values()) or 1
    lines = ["VEHICLES SEEN  (upper bound)"]
    lines += [f"  {NAMES.get(c, c):<11}{k:>5}{k / total:>7.0%}" for c, k in
              sorted(seen.items(), key=lambda kv: -kv[1])]
    lines += [f"  {'total':<11}{total:>5}", ""]
    share = {c: v / max(n, 1) for c, v in share_sum.items()}
    top = sorted(share.items(), key=lambda kv: -kv[1])[:2]
    lines += ["OCCUPANCY  (share of vehicle-seconds)",
              "  " + "   ".join(f"{NAMES.get(c, c)} {v:.0%}" for c, v in top),
              "",
              f"  in frame     avg {det_sum / max(n, 1):4.1f}   peak {peak:3d}",
              # a clean track would live ~10 s; anything near 1 s is ByteTrack losing
              # vehicles in the pack, which is also what inflates the count above
              f"  id lifetime  avg {det_sum / total / fps:4.1f}s"]
    _panel(canvas, lines, corner, safe_bottom)


def render(out_dir: Path, max_dim=MAX_DIM, safe_bottom=0, name="annotated.mp4",
           totals_corner="br"):
    df = pd.read_parquet(out_dir / "tracks.parquet")
    video = next(p for e in ("*.mp4", "*.MOV", "*.mov")
                 for p in Path("Input-videos").glob(e) if p.stem == out_dir.name)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = max_dim / max(w, h)
    size = (round(w * scale), round(h * scale))

    box = sv.BoxAnnotator(thickness=3, color_lookup=sv.ColorLookup.CLASS)
    trace = sv.TraceAnnotator(thickness=3, trace_length=TRACE_FRAMES,
                              position=sv.Position.BOTTOM_CENTER,
                              color_lookup=sv.ColorLookup.CLASS)
    label = sv.LabelAnnotator(text_scale=0.6, text_thickness=2,
                              color_lookup=sv.ColorLookup.CLASS)
    # mp4v writes ~20 Mbit/s here; H.264 is a quarter of that and plays everywhere
    path = str(out_dir / name)
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"avc1"), fps, size)
    if not writer.isOpened():
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    by_frame = dict(tuple(df.groupby("frame_idx")))
    # a track's class flickers frame to frame, so the tally holds the latest one per id
    # rather than counting each flicker as a new vehicle
    cls_of, tally, i = {}, dict(seen={}, share_sum={}, frames=0, peak=0, dets=0, t=0.0), 0
    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        rows = by_frame.get(i)
        det = sv.Detections.empty()
        per_class = {}
        if rows is not None:
            det = sv.Detections(xyxy=rows[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                                class_id=rows.class_id.to_numpy(int),
                                tracker_id=rows.track_id.to_numpy(int))
            per_class = rows.class_id.value_counts().to_dict()
            cls_of.update(zip(det.tracker_id.tolist(), det.class_id.tolist()))
            tally["frames"] += 1
            tally["dets"] += len(det)
            tally["peak"] = max(tally["peak"], len(det))
            for c, k in per_class.items():
                tally["share_sum"][c] = tally["share_sum"].get(c, 0) + k / len(det)
            frame = trace.annotate(frame, det)
            frame = box.annotate(frame, det)
            frame = label.annotate(frame, det, labels=[
                f"{NAMES.get(c, c)} #{t}" for c, t in zip(det.class_id, det.tracker_id)])
        tally["seen"] = Counter(cls_of.values())
        tally["t"] = i / fps
        _live(frame, i / fps, per_class)
        _totals(frame, tally, fps, safe_bottom, totals_corner)
        writer.write(cv2.resize(frame, size))
        i += 1

    cap.release()
    writer.release()
    print(f"{out_dir / name}: {i} frames, {len(cls_of)} vehicles seen")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--max-dim", type=int, default=MAX_DIM, help="longest side, px")
    ap.add_argument("--safe-bottom", type=int, default=0,
                    help="lift the bottom panel by N px, clear of a Shorts/Reels UI overlay")
    ap.add_argument("--out", default="annotated.mp4", help="output filename")
    ap.add_argument("--totals-corner", default="br", choices=["br", "tr", "tl"],
                    help="where the running summary sits; tr keeps a tall frame's lower half "
                         "free for text cards")
    a = ap.parse_args()
    for d in a.dirs:
        render(d, a.max_dim, a.safe_bottom, a.out, a.totals_corner)
