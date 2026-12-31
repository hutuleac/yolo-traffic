"""Score tracker output against hand-followed vehicles, and re-run ByteTrack on cached boxes.

tracks.json holds four 4 s windows. In each, a few vehicles carry a fixed name and one point
every 15 frames. Windows A and B are for tuning, C and D are held out.
"""
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

TRUTH = Path(__file__).parent / "tracks.json"


def score_tracks(boxes_by_frame, points):
    """boxes_by_frame: {frame: [(track_id, xyxy), ...]}; points: [[frame, name, x, y], ...].

    covered  labelled points that fall in a tracked box (one box per vehicle per frame)
    ids      distinct (vehicle, id) pairs: ids == vehicles means nothing was split
    merges   ids that were matched to two or more different vehicles
    """
    frames, pairs, covered = {}, set(), 0
    for frame, name, x, y in points:
        frames.setdefault(frame, []).append((name, x, y))
    for frame, pts in frames.items():
        boxes = boxes_by_frame.get(frame, [])
        cost = np.full((len(pts), len(boxes)), 1e6)
        for i, (_, x, y) in enumerate(pts):
            for j, (_, b) in enumerate(boxes):
                if b[0] <= x <= b[2] and b[1] <= y <= b[3]:
                    cost[i, j] = np.hypot((x - (b[0] + b[2]) / 2) / (b[2] - b[0]),
                                          (y - (b[1] + b[3]) / 2) / (b[3] - b[1]))
        for i, j in zip(*linear_sum_assignment(cost)):
            if cost[i, j] < 1e6:
                covered += 1
                pairs.add((pts[i][0], boxes[j][0]))
    owners = {}
    for name, tid in pairs:
        owners.setdefault(tid, set()).add(name)
    return dict(points=len(points), covered=covered, vehicles=len({n for n, _ in pairs}),
                ids=len(pairs), merges=sum(len(v) > 1 for v in owners.values()))


def replay(cache, conf, params):
    """Run ultralytics' ByteTrack over cached detections. cache: [(n, 6) xyxy conf cls] per frame.

    Returns rows of (frame, track_id, class_id, x1, y1, x2, y2), frame counted from 0.
    """
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker

    tracker = BYTETracker(args=Namespace(**params))
    rows = []
    for i, det in enumerate(cache):
        det = det[det[:, 4] >= conf]
        # an empty frame still goes in: model.track() ages lost tracks on it too
        for t in tracker.update(Boxes(det, (1920, 1080))):
            x1, y1, x2, y2, tid, _, cls = t[:7]
            rows.append((i, int(tid), int(cls), x1, y1, x2, y2))
    return rows
