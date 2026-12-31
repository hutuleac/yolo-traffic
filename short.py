"""Cut a vertical Short (1080x1920) from the annotated clips + an animated chart outro.

    uv run python render.py output/IMG_0650 --max-dim 1920 --safe-bottom 420 --out short_src.mp4
    uv run python short.py 1

The spec for each episode lives in EPISODES below: a list of shots, each a slice of a source
video plus timed text cards. Nothing here is generic — it is a cutting list with a renderer
attached, which is the smallest thing that turns four parquet files into something postable.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
SAFE_BOTTOM = 420          # YouTube Shorts paints its buttons over roughly this much
FONT = "/System/Library/Fonts/SFNS.ttf"
FADE = 8                   # frames of cross-fade on every text card
OUT = Path("output/shorts")

INK = (255, 255, 255)
DIM = (188, 188, 194)
COLORS = {"motorcycle": (255, 138, 61), "car": (255, 90, 95),
          "truck": (52, 199, 89), "bus": (10, 132, 255)}


def font(size, weight="Bold"):
    f = ImageFont.truetype(FONT, size)
    f.set_variation_by_name(weight)
    return f


def card(img, lines, y, alpha=1.0, scrim=True, align="left"):
    """A caption strip: text over a soft scrim. lines are (text, size, weight, colour).

    It lives in the lower third, not at the very bottom of the frame. YouTube's own safe
    area reserves roughly the bottom 20% (384 px here) for its buttons and the channel
    strip, so text placed at the true bottom is covered on the platform it is cut for.
    """
    if alpha <= 0.01:
        return img
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    fonts = [font(s, w) for _, s, w, _ in lines]
    sizes = [d.textbbox((0, 0), t, font=f) for (t, *_), f in zip(lines, fonts)]
    heights = [b[3] - b[1] + 22 for b in sizes]
    width = max(b[2] - b[0] for b in sizes)
    top = y - sum(heights) // 2
    pad = 30
    if scrim:  # over footage the text needs its own ground; over the dark outro it does not
        # a fixed-width strip rather than a bubble that resizes with every card
        d.rounded_rectangle([60, top - pad, W - 60, top + sum(heights) + pad],
                            radius=24, fill=(0, 0, 0, 120))
    cy = top
    for (t, s, w, col), f, b, h in zip(lines, fonts, sizes, heights):
        x = 100 if align == "left" else (W - (b[2] - b[0])) // 2
        d.text((x - b[0], cy - b[1] + 11), t, font=f, fill=col + (255,))
        cy += h
    return Image.alpha_composite(img.convert("RGBA"),
                                 Image.blend(Image.new("RGBA", img.size, (0, 0, 0, 0)),
                                             layer, alpha)).convert("RGB")


def video_frames(path, t0, t1):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():  # a missing source would silently cut a shorter Short
        raise SystemExit(f"cannot open {path} — run render.py first (see the module docstring)")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    for _ in range(int((t1 - t0) * fps)):
        ok, f = cap.read()
        if not ok:
            break
        yield cv2.resize(f, (W, H)) if f.shape[:2] != (H, W) else f
    cap.release()


def bar_chart_frames(title, rows, note, seconds, grow=0.6, color=None, full=None):
    """Horizontal bars that grow in, then hold. rows are (label, value, suffix)."""
    n = int(seconds * FPS)
    total = full or max(v for _, v, _ in rows)  # bar length of a full track
    for i in range(n):
        k = min(1.0, i / max(grow * FPS, 1))
        k = 1 - (1 - k) ** 3                                    # ease out
        img = Image.new("RGB", (W, H), (11, 11, 12))
        d = ImageDraw.Draw(img)
        d.text((90, 400), title, font=font(70, "Heavy"), fill=INK)
        y = 560
        for label, value, suffix in rows:
            d.text((90, y), label, font=font(46, "Medium"), fill=DIM)
            d.text((W - 90 - d.textlength(f"{value:g}{suffix}", font=font(52, "Bold")), y - 4),
                   f"{value * k:.0f}{suffix}", font=font(52, "Bold"), fill=INK)
            bar = int((W - 180) * value / total * k)
            d.rounded_rectangle([90, y + 72, W - 90, y + 104], radius=16, fill=(38, 38, 42))
            if bar > 32:
                d.rounded_rectangle([90, y + 72, 90 + bar, y + 104], radius=16,
                                    fill=color or COLORS.get(label, (255, 255, 255)))
            y += 175
        # the note follows the last bar; parking it at a fixed height collided with row 4
        for j, line in enumerate(note):
            d.text((90, y + 40 + j * 58), line, font=font(38, "Medium"), fill=DIM)
        yield cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def title_frames(lines, seconds):
    for _ in range(int(seconds * FPS)):
        img = Image.new("RGB", (W, H), (11, 11, 12))
        yield cv2.cvtColor(np.array(card(img, lines, H // 2 - 180, scrim=False,
                                         align="center")),
                           cv2.COLOR_RGB2BGR)


def overlay(frames, cards):
    """cards are (start_s, dur_s, y, lines) in shot-relative time.

    The clip FREEZES while a card is on screen and resumes after it. Text over moving
    traffic asks the viewer to read and watch at once, and they do neither; a still frame
    gives the sentence its own beat, and the motion restarting is its own small cut.
    """
    pending = sorted(cards, key=lambda c: c[0])
    for i, f in enumerate(frames):
        while pending and i >= int(pending[0][0] * FPS):
            _, dur, y, lines = pending.pop(0)
            n = int(dur * FPS)
            held = Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            for k in range(n):
                a = min(k / FADE, (n - k) / FADE, 1.0)
                yield cv2.cvtColor(np.array(card(held, lines, y, max(a, 0.0), align="left")),
                                   cv2.COLOR_RGB2BGR)
        yield f


def big(t):
    return (t, 60, "Bold", INK)


def small(t):
    return (t, 36, "Medium", DIM)


S649 = Path("output/IMG_0649/short_src.mp4")
S650 = Path("output/IMG_0650/short_src.mp4")
S655 = Path("output/IMG_0655/short_src.mp4")
S656 = Path("output/IMG_0656/short_src.mp4")
AMBER, RED = (255, 138, 61), (255, 90, 95)

EPISODES = {
    1: dict(
        name="01-can-my-phone-count-this",
        # open on the tracking already running: boxes and classes in frame 1, no cold open
        shots=[
            (S650, 0.0, 5.0, [(0.8, 2.6, 1330, [big("Bangkok. Wednesday night."),
                                                small("every box is one tracked vehicle")])]),
            (S650, 5.0, 11.0, [(1.0, 2.8, 1330, [big("Can it count all of this?"),
                                                 small("YOLO26 + ByteTrack, on a laptop")]),
                               (4.0, 2.8, 1330, [big("Detected. Tracked. Classified."),
                                                 small("car / scooter / truck / bus")])]),
            (S650, 22.0, 28.0, [(0.8, 2.8, 1330, [big("285 tracks in 51 seconds"),
                                                  small("upper bound: a lost id counts twice")])]),
            (S656, 12.0, 19.0, [(0.8, 2.8, 1330, [big("4 in 10 are scooters"),
                                                  small("measured, not guessed")])]),
        ],
        charts=[("Who owns this road?",
                 [("car", 50.0, "%"), ("motorcycle", 39.3, "%"),
                  ("truck", 7.6, "%"), ("bus", 2.8, "%")],
                 ["average share per frame, 224 s of footage",
                  "1201 track ids  ·  YOLO26 + ByteTrack"], 6.5)],
        outro=[("Weekend build.", 96, "Heavy", INK),
               ("", 30, "Medium", DIM),
               ("Python · YOLO26 · ByteTrack", 50, "Medium", DIM),
               ("", 30, "Medium", DIM),
               ("Part 2 tomorrow:", 50, "Semibold", INK),
               ("why the camera nearly killed the project", 46, "Medium", DIM)],
    ),
    2: dict(
        name="02-the-check-that-nearly-killed-it",
        shots=[
            (S649, 20.0, 26.0, [(0.8, 2.8, 1330, [big("This footage nearly failed."),
                                                  small("and the tracker was not the problem")])]),
            (S649, 100.0, 107.0, [(1.0, 2.8, 1330, [big("The camera never stops moving"),
                                                    small("handheld, from a footbridge")]),
                                  (4.2, 2.8, 1330, [big("A counting line needs a still frame"),
                                                    small("mine drifted 9322 px")])]),
            (S649, 165.0, 172.0, [(0.8, 2.8, 1330, [big("So I measured that first"),
                                                    small("ORB + RANSAC, before any analysis")])]),
        ],
        charts=[("Camera drift, peak",
                 [("IMG_0649", 9322, " px"), ("IMG_0655", 5179, " px"),
                  ("IMG_0656", 1751, " px"), ("IMG_0650", 852, " px")],
                 ["a fixed counting line tolerates about 10 px",
                  "all four clips: fail  ·  measured, then re-planned"], 6.5, RED)],
        outro=[("Check the camera first.", 84, "Heavy", INK),
               ("", 30, "Medium", DIM),
               ("Python · OpenCV · ORB + RANSAC", 50, "Medium", DIM),
               ("", 30, "Medium", DIM),
               ("Part 3 tomorrow:", 50, "Semibold", INK),
               ("half my vehicles were ghosts", 46, "Medium", DIM)],
    ),
    3: dict(
        name="03-half-my-vehicles-were-ghosts",
        shots=[
            (S655, 2.0, 8.0, [(0.8, 2.8, 1330, [big("Every flicker was a new vehicle"),
                                                small("the tracker kept losing them")])]),
            (S655, 43.5, 50.5, [(1.0, 2.8, 1330, [big("One line of config did it"),
                                                  small("conf 0.25 → 0.10")]),
                                (4.2, 2.8, 1330, [big("The filter ran before the tracker"),
                                                  small("so it never saw the weak detections")])]),
            (S655, 35.0, 42.0, [(0.8, 2.8, 1330, [big("Same footage. 40% fewer ids."),
                                                  small("ByteTrack, doing what it was built for")])]),
        ],
        charts=[("Tracked ids, same 224 s",
                 [("before", 3092, ""), ("config fix", 1851, ""), ("today", 1201, "")],
                 ["median id life 0.53 s → 1.67 s → 3.60 s",
                  "today: merged boxes, YOLO26s, re-tuned tracker"], 6.5, AMBER)],
        outro=[("Read the config", 84, "Heavy", INK),
               ("of the thing you are wrapping.", 62, "Bold", INK),
               ("", 30, "Medium", DIM),
               ("Part 4 tomorrow:", 50, "Semibold", INK),
               ("the number that survived", 46, "Medium", DIM)],
    ),
    4: dict(
        name="04-the-number-that-survived",
        shots=[
            (S656, 2.0, 8.0, [(0.8, 2.8, 1330, [big("Four clips. One question."),
                                                small("how much of this road is scooters?")])]),
            (S656, 15.0, 22.0, [(1.0, 2.8, 1330, [big("39%. 38%. 40%."),
                                                  small("three clips, three framings")]),
                                (4.2, 2.8, 1330, [big("The fourth said 29%"),
                                                  small("same city, same night")])]),
            (S650, 37.0, 44.0, [(0.8, 2.8, 1330, [big("It panned off the stop line"),
                                                  small("that number is the camera, not the road")])]),
        ],
        charts=[("Scooter share by clip",
                 [("IMG_0656", 40, "%"), ("IMG_0649", 39, "%"),
                  ("IMG_0655", 38, "%"), ("IMG_0650", 29, "%")],
                 ["average share per frame",
                  "the outlier is a framing artifact, not a finding"], 6.5, AMBER)],
        outro=[("Measure the sample,", 76, "Heavy", INK),
               ("not just the number.", 76, "Heavy", INK),
               ("", 30, "Medium", DIM),
               ("Python · YOLO26 · ByteTrack · pandas", 46, "Medium", DIM),
               ("that is the whole series", 44, "Medium", DIM)],
    ),
}


def build(ep):
    spec = EPISODES[ep]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{spec['name']}.mp4"
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
    n = 0
    for src, t0, t1, cards in spec["shots"]:
        for f in overlay(video_frames(src, t0, t1), cards):
            vw.write(f)
            n += 1
    for title, rows, note, secs, *rest in spec["charts"]:
        for f in bar_chart_frames(title, rows, note, secs, color=rest[0] if rest else None):
            vw.write(f)
            n += 1
    for f in title_frames(spec["outro"], 3.5):
        vw.write(f)
        n += 1
    vw.release()
    print(f"{path}: {n} frames, {n / FPS:.1f}s")


if __name__ == "__main__":
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
