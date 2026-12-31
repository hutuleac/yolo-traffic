"""Zone-free analysis: what the footage still supports when the camera pans.

Line counts and queue waits need a fixed frame (see step0.py). Modal split does not:
every metric here is a share of what is visible, so a moving camera changes the sample
but not the arithmetic.
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
SEGMENT_S = 10.0


def frame_shares(df):
    """Per-frame class proportions, indexed by video time. Their mean is the occupancy
    split: the average frame's class mix, which fragmentation and re-entry cannot inflate.
    It weights every frame equally, so it is not the pooled vehicle-seconds share."""
    per_frame = df.groupby(["video_time_s", "class_id"]).size().unstack(fill_value=0)
    return per_frame.div(per_frame.sum(axis=1), axis=0)


def track_share(df, min_seconds):
    """Same split counted by unique track — the cross-check. Class is a majority vote.
    min_seconds drops noise tracks here and ONLY here: one 3-frame reflection is a bogus
    vehicle in this count, but it is 3 frames of real evidence in the occupancy share, and
    dropping it would delete fragmented scooters while leaving dwelling cars intact."""
    dur = df.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min())
    df = df[df.track_id.isin(dur[dur >= min_seconds].index)]
    cls = df.groupby("track_id").class_id.agg(lambda s: s.mode().iloc[0])
    return cls.value_counts(normalize=True)


def id_inflation(df, max_gap_s=0.5, max_jump_h=1.0):
    """Lower bound on how often ByteTrack re-issues an id to a vehicle it already had.

    A birth is treated as a re-issue when a track of the same class died within
    max_gap_s and within one box-height of where this one starts. This is a diagnostic
    ONLY — it is never used to correct a count. Identity resolution is out of scope
    (see CLAUDE.md), and a heuristic good enough to flag inflation is not good enough
    to produce a number. It catches one short hop, so real inflation is higher: a
    scooter hidden behind a bus for two seconds, or panned off frame and back, is missed.
    """
    df = df.sort_values("video_time_s")
    g = df.groupby("track_id")
    first, last = g.head(1).set_index("track_id"), g.tail(1).set_index("track_id")
    born = pd.DataFrame({"t": first.video_time_s, "cls": first.class_id,
                         "x": (first.x1 + first.x2) / 2, "y": first.y2,
                         "h": first.y2 - first.y1}).sort_values("t")
    died = pd.DataFrame({"t": last.video_time_s, "cls": last.class_id,
                         "x": (last.x1 + last.x2) / 2, "y": last.y2,
                         "h": last.y2 - last.y1}).sort_values("t")
    dt = died.t.to_numpy()
    used, hops = set(), 0
    for tid, b in born.iterrows():
        lo, hi = np.searchsorted(dt, [b.t - max_gap_s, b.t])
        for did in died.index[lo:hi]:
            d = died.loc[did]
            if did in used or did == tid or d.cls != b.cls:
                continue
            if np.hypot(d.x - b.x, d.y - b.y) <= max_jump_h * max(d.h, b.h):
                used.add(did)
                hops += 1
                break
    n = len(born)
    return n, n - hops, n / max(n - hops, 1)


def report(out_dir: Path, cfg: dict):
    df = pd.read_parquet(out_dir / "tracks.parquet")
    shares = frame_shares(df)
    occ, trk = shares.mean(), track_share(df, cfg["min_track_seconds"])
    span = df.video_time_s.max() - df.video_time_s.min()
    print(f"\n{out_dir.name}: {span:.0f}s, {df.track_id.nunique()} tracks, "
          f"{df.frame_idx.nunique()} frames with a detection")
    print(f"mean vehicles in frame: {len(df) / df.frame_idx.nunique():.1f}")
    ids, stitched, ratio = id_inflation(df)
    life = df.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min())
    print(f"id churn: median life {life.median():.2f}s, {(life < 0.5).mean():.0%} under 0.5s, "
          f"{ids - stitched} of {ids} ids look like re-issues "
          f"— counts inflated by at least {ratio:.2f}x\n")
    by_seg = shares.groupby((shares.index // SEGMENT_S) * SEGMENT_S).mean().fillna(0)
    by_seg.index.name = "seg"
    print(f"{'class':<12}{'occupancy':>11}{'by track':>11}   segment range")
    for cid in occ.sort_values(ascending=False).index:
        lo, hi = by_seg[cid].quantile([0.1, 0.9])
        print(f"{NAMES.get(cid, cid):<12}{occ[cid]:>10.1%}{trk.get(cid, 0):>11.1%}"
              f"   {lo:>6.1%} – {hi:.1%}")

    # the pan resamples the scene; a split that holds segment to segment is about the
    # traffic, one that swings with the framing is about the camera
    print(f"\nper {SEGMENT_S:.0f}s segment:")
    print(by_seg.rename(columns=NAMES).to_string(float_format=lambda v: f"{v:6.1%}"))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7))
    counts = df.groupby(["video_time_s", "class_id"]).size().unstack(fill_value=0)
    counts.rename(columns=NAMES).rolling(15, min_periods=1).mean().plot.area(ax=ax1, lw=0)
    ax1.set_ylabel("vehicles in frame")
    ax1.set_xlabel("video time (s)")
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax1.set_title(f"{out_dir.name} — fleet composition (camera pans; shares, not flow)")
    by_seg.rename(columns=NAMES).plot.bar(stacked=True, ax=ax2, width=0.9)
    ax2.get_legend().remove()  # same classes and colours as the legend beside ax1
    ax2.set_ylabel("average per-frame share")
    ax2.set_xlabel("segment start (s)")
    path = out_dir / "fleet.png"
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"\nwrote {path}")


if __name__ == "__main__":
    import process
    for d in (sys.argv[1:] or sys.exit(__doc__)):
        report(Path(d), process.load_config())
