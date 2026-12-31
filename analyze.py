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


def net_crossing(px, py, t, line):
    """(direction, time) of a track's net crossing of the line SEGMENT, or (0, None).

    Zeros (exactly on the line) are carried forward, not treated as a side, so a vehicle
    that stops on the stop bar and retreats is not counted. Crossing the line's extension
    past either end does not count. Back-and-forth jitter cancels out: one track is at most
    one crossing per line. direction is +1 (a_to_b) or -1 (b_to_a).
    """
    s = _side(px, py, line)
    on_a_side = s != 0
    px, py, t, s = px[on_a_side], py[on_a_side], t[on_a_side], s[on_a_side]
    a, b = line[0], line[1]
    flips = []
    for k in np.nonzero(np.diff(s))[0]:
        step = [(px[k], py[k]), (px[k + 1], py[k + 1])]
        if _side(*a, step) * _side(*b, step) <= 0:  # the line's ends straddle the movement
            flips.append((int(np.sign(s[k + 1] - s[k])), t[k + 1]))
    net = int(np.sign(sum(d for d, _ in flips)))
    return net, next((when for d, when in reversed(flips) if d == net), None)


def _crossings(df, line, anchor):
    """Yield (track_id, direction, time) for every track that net-crosses the line."""
    ax, ay = anchors(df, anchor)
    for tid, g in df.assign(_ax=ax, _ay=ay).groupby("track_id"):
        d, when = net_crossing(g._ax.to_numpy(), g._ay.to_numpy(),
                               g.video_time_s.to_numpy(), line)
        if d:
            yield tid, d, when


def line_crossings(df, lines, anchor="bottom_center"):
    """Directional counts per line, split by each track's majority class."""
    classes = track_classes(df) if len(df) else {}
    out = {}
    for name, line in lines.items():
        counts = {"a_to_b": 0, "b_to_a": 0, "by_class": {}}
        for tid, d, _ in _crossings(df, line, anchor):
            counts["a_to_b" if d > 0 else "b_to_a"] += 1
            cname = CLASS_NAMES.get(int(classes[tid]), str(classes[tid]))
            counts["by_class"][cname] = counts["by_class"].get(cname, 0) + 1
        out[name] = counts
    return out


# --- 2. modal split -----------------------------------------------------------------------

def modal_split(df):
    counts = track_classes(df).map(lambda c: CLASS_NAMES.get(int(c), str(c))).value_counts()
    return pd.DataFrame({"vehicles": counts, "share_pct": (100 * counts / counts.sum()).round(1)})


# --- 3. queue wait ------------------------------------------------------------------------

def longest_stop(x, y, t, limit):
    """Longest span of time over which the anchor stays within `limit` px (bbox diagonal)."""
    best, a = 0.0, 0
    for b in range(len(t)):
        while np.hypot(np.ptp(x[a:b + 1]), np.ptp(y[a:b + 1])) > limit:
            a += 1
        best = max(best, float(t[b] - t[a]))
    return best


def queue_waits(df, box, max_travel=1.0, anchor="bottom_center", min_stop_s=2.0):
    """Seconds of each track's longest stationary spell inside `box`.

    Only the stop counts: a vehicle that waits and then drives off is still a queued
    vehicle. Travel is normalised by box height, so a vehicle far up the road is not judged
    still just because perspective shrinks its pixel movement. Spells under min_stop_s are
    ordinary movement, not queueing.
    """
    poly = np.array(box, np.int32)
    ax, ay = anchors(df, anchor)
    inside = np.array([cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0
                       for x, y in zip(ax, ay)], dtype=bool)
    d = df.assign(_ax=ax, _ay=ay)[inside]
    waits = {}
    for tid, g in d.groupby("track_id"):
        stop = longest_stop(g._ax.to_numpy(), g._ay.to_numpy(), g.video_time_s.to_numpy(),
                            max_travel * (g.y2 - g.y1).median())
        if stop >= min_stop_s:
            waits[tid] = stop
    return pd.Series(waits, dtype=float, name="wait_s")


# --- 4. signal cycle ----------------------------------------------------------------------

def flow_series(df, lines, anchor="bottom_center"):
    """Crossings per second of video, summed over all lines — the signal's heartbeat."""
    last = int(np.ceil(df.video_time_s.max())) if len(df) else 0
    flow = pd.Series(0, index=np.arange(last + 1), dtype=float)
    for line in lines.values():
        for _, _, when in _crossings(df, line, anchor):
            flow[int(when)] += 1
    return flow


def signal_cycle(flow, lag_range=(30, 180), min_strength=0.2):
    """Autocorrelation peak of the flow series. Traffic lights make it periodic; the lag
    of the strongest repeat is the cycle length in seconds.

    ponytail: argmax over a lag window, not a periodogram. Returns None when the footage
    is shorter than two cycles or nothing repeats. 0.2 sits between a planted period (~0.85)
    and random traffic (under 0.1); untuned on real footage, none of which passes the gate.
    """
    lo, hi = lag_range
    x = flow.to_numpy(dtype=float)
    x = x - x.mean()
    if len(x) < 2 * hi or not x.any():
        return None
    ac = np.correlate(x, x, mode="full")[len(x) - 1:]
    ac = ac / ac[0]
    # a period is a repeat that stands out: a local peak, not the edge of a decaying slope
    peaks = [k for k in range(lo, hi + 1)
             if ac[k] >= min_strength and ac[k] >= ac[k - 1] and ac[k] >= ac[k + 1]]
    return int(max(peaks, key=lambda k: ac[k])) if peaks else None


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
    if len(split):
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
    waits = (queue_waits(df, box, cfg.get("queue_max_travel", 1.0), cfg["anchor"],
                         cfg.get("queue_min_seconds", 2.0))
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
Signal cycle: {f'≈ {cycle} s' if cycle else 'not resolved (no repeating pattern, or footage too short)'}.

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
