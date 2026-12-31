"""Tune ByteTrack per detector, then score the winners on held-out footage. Run from the repo root:

    uv run python eval/sweep.py <cache-dir>

Detection runs once per section and is cached (a few minutes on a GPU); every tracker setting
then replays the cache. Selection rule, fixed before the first run, on the tuning windows A and B:
among settings that lose at most 2% of the best coverage, merge no more vehicles than the current
settings and keep 95% of their tracked boxes per frame, take the fewest ids per vehicle, then the
fewest ids per tracked box over the whole tuning sections.
"""
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1]))
import fleet  # noqa: E402
from tracks import TRUTH, replay, score_tracks  # noqa: E402

FRAMES = 900
SECTIONS = {"t0656": ("0656", 0), "t0649": ("0649", 900),                        # tune
            "h0655": ("0655", 300), "h0650": ("0650", 300), "h0649": ("0649", 4500)}  # held out
TUNE, HELD = ["t0656", "t0649"], ["h0655", "h0650", "h0649"]
WINDOW_SECTION = {"A": "t0656", "B": "t0649", "C": "h0655", "D": "h0650"}
DETECTORS = {"11s": ("yolo11s.pt", 0.6, {}),
             "26s6": ("yolo26s.pt", 0.6, {"end2end": False}),
             "26s5": ("yolo26s.pt", 0.5, {"end2end": False})}
BASE = yaml.safe_load((Path(__file__).parents[1] / "bytetrack_traffic.yaml").read_text())
CURRENT = dict(conf=0.10, track_high_thresh=0.25, new_track_thresh=0.25, match_thresh=0.9,
               fuse_score=True)
GRID = dict(conf=[0.05, 0.10, 0.15], track_high_thresh=[0.15, 0.25, 0.4],
            new_track_thresh=[0.25, 0.35, 0.5], match_thresh=[0.8, 0.9, 0.95],
            fuse_score=[True, False])


def build_cache(folder):
    for tag, (weights, iou, extra) in DETECTORS.items():
        todo = [s for s in SECTIONS if not (folder / f"det_{tag}_{s}.npz").exists()]
        if not todo:
            continue
        import cv2
        import torch
        from ultralytics import YOLO
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        model = YOLO(weights)
        for name in todo:
            video, start = SECTIONS[name]
            cap = cv2.VideoCapture(f"Input-videos/IMG_{video}.MOV")
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            out = {}
            for i in range(FRAMES):
                ok, frame = cap.read()
                if not ok:
                    break
                # **extra on every call, the first one above all: it fixes which head loads
                r = model.predict(frame, conf=0.05, iou=iou, agnostic_nms=True, imgsz=1280,
                                  classes=[1, 2, 3, 5, 7], device=dev, verbose=False, **extra)
                out[str(i)] = r[0].boxes.data.cpu().numpy()
            np.savez_compressed(folder / f"det_{tag}_{name}.npz", **out)
            print("cached", tag, name, len(out), flush=True)


def load(folder, tag, name):
    z = np.load(folder / f"det_{tag}_{name}.npz")
    return [z[str(i)] for i in range(len(z.files))]


def run(folder, tag, setting, sections):
    """One tracker setting on some sections: truth scores plus whole-section proxies."""
    params = dict(BASE, **{k: v for k, v in setting.items() if k != "conf"},
                  track_low_thresh=setting["conf"])
    truth = json.loads(TRUTH.read_text())
    total = dict(points=0, covered=0, vehicles=0, ids=0, merges=0)
    all_ids = frames = boxes = 0
    lives, shares = [], []
    for name in sections:
        rows = replay(load(folder, tag, name), setting["conf"], params)
        d = pd.DataFrame(rows, columns=["frame_idx", "track_id", "class_id",
                                        "x1", "y1", "x2", "y2"])
        d["video_time_s"] = d.frame_idx / 30
        all_ids += d.track_id.nunique()
        boxes += len(d)
        frames += d.frame_idx.nunique()
        lives += list(d.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min()))
        shares.append(fleet.frame_shares(d))
        for window, w in truth.items():
            if WINDOW_SECTION[window] != name:
                continue
            start = SECTIONS[name][1]
            by_frame = {}
            for f, tid, _, *xyxy in rows:
                by_frame.setdefault(f + start, []).append((tid, xyxy))
            for k, v in score_tracks(by_frame, w["points"]).items():
                total[k] += v
    share = pd.concat(shares).fillna(0).mean()
    return dict(total, all_ids=all_ids, per_frame=boxes / frames,
                life=float(np.median(lives)), car=float(share.get(2, 0)),
                scooter=float(share.get(3, 0)))


def choose(results):
    """results: [(setting, scores)], including CURRENT. Applies the rule in the docstring."""
    current = next(r for s, r in results if s == CURRENT)
    best_cover = max(r["covered"] for _, r in results)
    ok = [(s, r) for s, r in results
          if r["covered"] >= best_cover - 0.02 * r["points"]
          and r["merges"] <= current["merges"]
          and r["per_frame"] >= 0.95 * current["per_frame"]]
    if not ok:
        return CURRENT, current
    return min(ok, key=lambda x: (x[1]["ids"] / max(x[1]["vehicles"], 1),
                                  x[1]["all_ids"] / x[1]["per_frame"]))


def line(label, r):
    return (f"{label:<22} covered {r['covered']:>3}/{r['points']:<3} ids {r['ids']:>2} for "
            f"{r['vehicles']:>2} vehicles  merges {r['merges']}  | all ids {r['all_ids']:>4} "
            f"boxes/frame {r['per_frame']:.1f} life {r['life']:.2f}s car {r['car']:.1%} "
            f"scooter {r['scooter']:.1%}")


def main(folder):
    folder = Path(folder)
    build_cache(folder)
    settings = [dict(zip(GRID, values)) for values in itertools.product(*GRID.values())]
    picked = {}
    with Pool() as pool:
        for tag in DETECTORS:
            scores = pool.starmap(run, [(folder, tag, s, TUNE) for s in settings])
            results = list(zip(settings, scores))
            picked[tag] = choose(results)[0]
            print(line(f"{tag} current, tune", next(r for s, r in results if s == CURRENT)))
            print(line(f"{tag} tuned, tune", choose(results)[1]))
            print(f"{tag} picked {picked[tag]}", flush=True)
        print("\nHELD OUT (C, D and three sections)")
        for tag in DETECTORS:
            for label, s in (("current", CURRENT), ("tuned", picked[tag])):
                print(line(f"{tag} {label}", run(folder, tag, s, HELD)))
                for name in HELD:
                    print("   ", line(name, run(folder, tag, s, [name])))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else sys.exit(__doc__))
