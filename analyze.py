"""Analytics over the track table, then the report.

Everything derives from tracks.parquet post-hoc, so `--analyze-only` stays a ~1 s loop.
That is why supervision's LineZone is not used: it only counts inside the tracking pass,
which would mean a full re-track for every threshold tweak.
"""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# COCO ids. Class 0 (person) is never tracked: YOLO fires on the rider *and* the bike,
# so including it would double-count every scooter.
CLASS_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


# --- loading and geometry ---------------------------------------------------------------

def anchors(df, anchor="bottom_center"):
    x = (df.x1 + df.x2) / 2
    return x, (df.y2 if anchor == "bottom_center" else (df.y1 + df.y2) / 2)


def load_tracks(path, cfg):
    """One filter point, so every metric counts the same population."""
    df = pd.read_parquet(path)
    span = df.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min())
    keep = span[span >= cfg.get("min_track_seconds", 0.5)].index
    return df[df.track_id.isin(keep)].sort_values(["track_id", "video_time_s"]).copy()


def track_classes(df):
    """Majority vote per track — class_id flickers frame to frame in a dense pack."""
    return df.groupby("track_id").class_id.agg(lambda s: s.mode().iat[0])


# --- 1. directional counts by class -------------------------------------------------------

def _side(px, py, line):
    """Sign of the 2D cross product: which side of the line the point falls on."""
    (ax, ay), (bx, by) = line[0], line[1]
    return np.sign((bx - ax) * (py - ay) - (by - ay) * (px - ax))


def line_crossings(df, lines, anchor="bottom_center"):
    """A crossing is a sign change of the side function along a track's path.

    Zeros (exactly on the line) are carried forward, not treated as a side, so a vehicle
    that stops on the stop bar and retreats is not counted.
    """
    ax, ay = anchors(df, anchor)
    df = df.assign(_ax=ax, _ay=ay)
    classes = track_classes(df)
    out = {}
    for name, line in lines.items():
        counts = {"a_to_b": 0, "b_to_a": 0, "by_class": {}}
        for tid, g in df.groupby("track_id"):
            s = _side(g._ax.to_numpy(), g._ay.to_numpy(), line)
            s = s[s != 0]
            if len(s) < 2:
                continue
            flips = np.diff(s)
            n_down, n_up = int((flips > 0).sum()), int((flips < 0).sum())
            if not (n_down or n_up):
                continue
            counts["a_to_b"] += n_down
            counts["b_to_a"] += n_up
            cname = CLASS_NAMES.get(int(classes[tid]), str(classes[tid]))
            counts["by_class"][cname] = counts["by_class"].get(cname, 0) + n_down + n_up
        out[name] = counts
    return out


# --- 2. modal split -----------------------------------------------------------------------

def modal_split(df):
    counts = track_classes(df).map(lambda c: CLASS_NAMES.get(int(c), str(c))).value_counts()
    return pd.DataFrame({"vehicles": counts, "share_pct": (100 * counts / counts.sum()).round(1)})


# --- 3. queue wait ------------------------------------------------------------------------

def queue_waits(df, box, max_travel=1.0, anchor="bottom_center"):
    """Seconds each track spends inside `box` while effectively stationary.

    Travel is normalised by box height, so a vehicle far up the road is not judged still
    just because perspective shrinks its pixel movement.
    """
    poly = np.array(box, np.int32)
    ax, ay = anchors(df, anchor)
    inside = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
                       for x, y in zip(ax, ay)])
    d = df.assign(_ax=ax, _ay=ay)[inside]
    waits = {}
    for tid, g in d.groupby("track_id"):
        if len(g) < 2:
            continue
        h = (g.y2 - g.y1).median()
        travel = np.hypot(g._ax.max() - g._ax.min(), g._ay.max() - g._ay.min()) / max(h, 1e-6)
        if travel <= max_travel:
            waits[tid] = float(g.video_time_s.max() - g.video_time_s.min())
    return pd.Series(waits, dtype=float, name="wait_s")


# --- 4. signal cycle ----------------------------------------------------------------------

def flow_series(df, lines, anchor="bottom_center"):
    """Crossings per second of video, summed over all lines — the signal's heartbeat."""
    ax, ay = anchors(df, anchor)
    d = df.assign(_ax=ax, _ay=ay)
    seconds = np.arange(0, int(np.ceil(df.video_time_s.max())) + 1)
    flow = pd.Series(0, index=seconds, dtype=float)
    for line in lines.values():
        for _, g in d.groupby("track_id"):
            s = _side(g._ax.to_numpy(), g._ay.to_numpy(), line)
            t = g.video_time_s.to_numpy()[s != 0]
            s = s[s != 0]
            for k in np.nonzero(np.diff(s))[0]:
                sec = int(t[k + 1])
                if sec in flow.index:
                    flow[sec] += 1
    return flow


def signal_cycle(flow, lag_range=(30, 180)):
    """Autocorrelation peak of the flow series. Traffic lights make it periodic; the lag
    of the strongest repeat is the cycle length in seconds.

    ponytail: argmax over a lag window, not a periodogram. Returns None when the footage
    is shorter than two cycles — one burst has no period to find.
    """
    lo, hi = lag_range
    x = flow.to_numpy(dtype=float)
    x = x - x.mean()
    if len(x) < 2 * hi or not x.any():
        return None
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    window = ac[lo:hi + 1]
    return int(lo + int(np.argmax(window)))


# --- reporting ----------------------------------------------------------------------------

def _md_table(frame, index_name):
    """ponytail: three lines instead of a tabulate dependency."""
    head = f"| {index_name} | " + " | ".join(map(str, frame.columns)) + " |"
    rule = "|---" * (len(frame.columns) + 1) + "|"
    fmt = lambda v: f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v)
    body = [f"| {i} | " + " | ".join(fmt(v) for v in r) + " |"
            for i, r in zip(frame.index, frame.to_numpy())]
    return "\n".join([head, rule, *body])


def _charts(out_dir, flow, waits, split, cycle):
    charts = Path(out_dir) / "charts"
    charts.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(flow.index, flow.rolling(5, center=True, min_periods=1).mean(), lw=1.5)
    ax.set(xlabel="seconds", ylabel="crossings/s (5 s mean)",
           title=f"flow{f' — cycle ≈ {cycle} s' if cycle else ''}")
    fig.tight_layout(); fig.savefig(charts / "flow.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    split.vehicles.plot.barh(ax=ax)
    ax.set(xlabel="vehicles", title="modal split")
    fig.tight_layout(); fig.savefig(charts / "modal_split.png", dpi=110); plt.close(fig)

    if len(waits):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(waits, bins=20)
        ax.set(xlabel="wait (s)", ylabel="vehicles", title="queue wait in the stop box")
        fig.tight_layout(); fig.savefig(charts / "queue_wait.png", dpi=110); plt.close(fig)


def analyze_video(out_dir, cfg):
    out_dir = Path(out_dir)
    df = load_tracks(out_dir / "tracks.parquet", cfg)
    zones = cfg["zones"]
    lines = {k: v for k, v in zones.items() if k.startswith("count_line")}
    box = zones.get("stop_box")

    crossings = line_crossings(df, lines, cfg["anchor"])
    split = modal_split(df)
    waits = (queue_waits(df, box, cfg.get("queue_max_travel", 1.0), cfg["anchor"])
             if box else pd.Series(dtype=float, name="wait_s"))
    flow = flow_series(df, lines, cfg["anchor"])
    cycle = signal_cycle(flow, tuple(cfg.get("cycle_lag_range", (30, 180))))

    duration = float(df.video_time_s.max()) if len(df) else 0.0
    metrics = {
        "duration_s": round(duration, 1),
        "vehicles": int(df.track_id.nunique()),
        "vehicles_per_minute": round(df.track_id.nunique() / (duration / 60), 1) if duration else 0,
        "crossings": crossings,
        "modal_split": split.to_dict("index"),
        "queue": {"queued_vehicles": int(len(waits)),
                  "median_wait_s": round(float(waits.median()), 1) if len(waits) else None,
                  "p90_wait_s": round(float(waits.quantile(0.9)), 1) if len(waits) else None},
        "signal_cycle_s": cycle,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    xtab = pd.DataFrame({n: c["by_class"] for n, c in crossings.items()}).fillna(0).astype(int)
    dirs = pd.DataFrame({n: {"a_to_b": c["a_to_b"], "b_to_a": c["b_to_a"]}
                         for n, c in crossings.items()})
    (out_dir / "summary.md").write_text(f"""# Intersection summary

{metrics['vehicles']} vehicles over {duration / 60:.1f} min — {metrics['vehicles_per_minute']}/min.
Signal cycle: {f'≈ {cycle} s' if cycle else 'not resolved (footage shorter than two cycles)'}.

## Directional counts

{_md_table(dirs, 'direction') if len(dirs) else '_no counting lines drawn_'}

## Crossings by class

{_md_table(xtab, 'class') if len(xtab) else '_none_'}

## Modal split

{_md_table(split, 'class')}

## Queue

{metrics['queue']['queued_vehicles']} vehicles stopped in the box — median wait \
{metrics['queue']['median_wait_s']} s, p90 {metrics['queue']['p90_wait_s']} s.

_Counts are an upper bound: in a dense pack ByteTrack fragments occluded vehicles, and the
rider and the bike are separate detections (person is excluded, the bike is counted)._
""")
    _charts(out_dir, flow, waits, split, cycle)
    print(f"{metrics['vehicles']} vehicles, cycle {cycle}s -> {out_dir/'summary.md'}")
    return metrics
