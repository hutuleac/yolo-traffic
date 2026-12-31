"""Step 0 gate: source resolution + camera drift. Usage: uv run python step0.py <video ...>

phaseCorrelate (as originally specced) returns noise on dense night traffic -- response
came back ~0.00 on every pair, because moving vehicles fill the frame and there is no
dominant global shift to lock onto. This uses ORB + RANSAC affine on the static
background instead, which rejects the moving foreground as outliers.
"""
import sys
import cv2
import numpy as np

STEP = 15          # sample every half second at 30 fps
STABLE_PX = 10.0   # a fixed counting line tolerates about this much wander


def drift_profile(path, step=STEP):
    """Cumulative camera translation (full-res px) at each sampled frame."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    orb = cv2.ORB_create(2000)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    prev, cum, prof, unmeasured = None, np.zeros(2), [], 0
    for i in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        # ponytail: half-res for speed; deltas scale back by 2. Full-res if 10 px ever gets tight.
        g = cv2.cvtColor(cv2.resize(frame, (w // 2, h // 2)), cv2.COLOR_BGR2GRAY)
        kp, des = orb.detectAndCompute(g, None)
        M = None
        if prev and des is not None and prev[1] is not None:
            m = sorted(bf.match(prev[1], des), key=lambda x: x.distance)[:400]
            if len(m) >= 10:
                src = np.float32([prev[0][x.queryIdx].pt for x in m])
                dst = np.float32([kp[x.trainIdx].pt for x in m])
                M, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                   ransacReprojThreshold=3)
                if M is not None:
                    cum = cum + np.array([M[0, 2], M[1, 2]]) * 2
        if prev and M is None:  # no estimate is not the same as no movement
            unmeasured += 1
        prev = (kp, des)
        prof.append((i / fps, cum.copy()))
    cap.release()
    return dict(w=w, h=h, fps=fps, n=n, dur=n / fps, prof=prof, unmeasured=unmeasured)


def longest_stable(prof, tol=STABLE_PX):
    """Longest span (seconds) over which the frame never wanders more than tol px."""
    best = 0.0
    for a in range(len(prof)):
        for b in range(a + 1, len(prof)):
            span = prof[a:b + 1]
            xs = [p[1][0] for p in span]
            ys = [p[1][1] for p in span]
            if max(xs) - min(xs) > tol or max(ys) - min(ys) > tol:
                break
            best = max(best, span[-1][0] - span[0][0])
    return best


def verdict(peak, unmeasured, pairs):
    """Fails closed: a gate that could not measure most of the clip has not passed it."""
    if pairs < 1 or unmeasured > 0.1 * pairs:
        return "FAIL"
    return "PASS" if peak <= STABLE_PX else "FAIL"


def main(paths):
    for path in paths:
        r = drift_profile(path)
        if r is None or not r["prof"]:
            print(f"{path}: CANNOT OPEN")
            continue
        peak = max(np.hypot(*c) for _, c in r["prof"])
        stable = longest_stable(r["prof"])
        pairs = len(r["prof"]) - 1
        result = verdict(peak, r["unmeasured"], pairs)
        print(f"{path}: {r['w']}x{r['h']} @ {r['fps']:.0f}fps  {r['dur']:.0f}s | "
              f"peak drift {peak:.0f} px | longest stable window {stable:.1f}s | "
              f"{r['unmeasured']}/{pairs} pairs unmeasured | {result}")


if __name__ == "__main__":
    main(sys.argv[1:] or sys.exit(__doc__))
