"""The checks that pin the non-obvious logic. Written before analyze.py."""
import numpy as np
import pandas as pd
import pytest

import analyze

LINE = [[0, 100], [200, 100]]  # horizontal, left-to-right


def track(tid, pts, cls=2, t0=0.0, dt=0.2, h=40):
    """A track as (cx, cy) anchor points; boxes are built to put the anchor at bottom_center."""
    return pd.DataFrame([
        {"frame_idx": i, "video_time_s": t0 + i * dt, "track_id": tid, "class_id": cls,
         "confidence": 0.9, "x1": x - 15, "y1": y - h, "x2": x + 15, "y2": y}
        for i, (x, y) in enumerate(pts)])


def test_crossing_counted_once_per_direction():
    df = pd.concat([track(1, [(100, 60), (100, 90), (100, 130)]),          # down: a_to_b
                    track(2, [(50, 140), (50, 110), (50, 70)], cls=3)])    # up: b_to_a
    counts = analyze.line_crossings(df, {"stop_bar": LINE})["stop_bar"]
    assert counts["a_to_b"] == 1
    assert counts["b_to_a"] == 1


def test_track_that_touches_the_line_does_not_cross():
    """Sitting exactly on the line, then retreating, is not a crossing."""
    df = track(1, [(100, 60), (100, 100), (100, 100), (100, 70)])
    counts = analyze.line_crossings(df, {"stop_bar": LINE})["stop_bar"]
    assert (counts["a_to_b"], counts["b_to_a"]) == (0, 0)


def test_crossing_is_attributed_to_the_majority_class():
    """One flickering frame must not move a scooter into the truck column."""
    df = track(1, [(100, 60), (100, 90), (100, 130)])
    df.loc[df.index[1], "class_id"] = 7  # a single truck frame on a car
    by_class = analyze.line_crossings(df, {"stop_bar": LINE})["stop_bar"]["by_class"]
    assert by_class == {"car": 1}


def test_queue_wait_excludes_vehicles_that_drove_through():
    """Both spend the same seconds in the box; only the stopped one is queueing."""
    box = [[0, 0], [200, 0], [200, 200], [0, 200]]
    stopped = track(1, [(100, 100)] * 20)                        # 4 s, no travel
    moving = track(2, [(100, 10 + i * 9) for i in range(20)])    # 4 s, ~4 box-heights
    waits = analyze.queue_waits(pd.concat([stopped, moving]), box, max_travel=1.0)
    assert set(waits.index) == {1}
    assert waits[1] == pytest.approx(3.8, abs=0.3)


def test_cycle_length_recovers_a_planted_period():
    """Crossings bursting every 90 s must read back as a 90 s cycle."""
    t = np.arange(0, 600)
    flow = pd.Series(np.where(t % 90 < 30, 8, 0), index=t)
    assert analyze.signal_cycle(flow, lag_range=(30, 180)) == pytest.approx(90, abs=2)


def test_durations_come_from_video_time_not_row_counts():
    """Same 4 s of presence at half the stride must report the same wait."""
    box = [[0, 0], [200, 0], [200, 200], [0, 200]]
    dense = track(1, [(100, 100)] * 21, dt=0.2)
    sparse = track(1, [(100, 100)] * 11, dt=0.4)
    a = analyze.queue_waits(dense, box, max_travel=1.0)[1]
    b = analyze.queue_waits(sparse, box, max_travel=1.0)[1]
    assert a == pytest.approx(b, abs=0.5)
