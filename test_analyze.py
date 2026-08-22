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


def test_stable_window_ignores_a_slow_pan():
    """A frame that holds still for 5 s then pans away must report the 5 s, not the whole clip."""
    import numpy as np

    import step0
    prof = [(t, np.array([0.0, 0.0])) for t in np.arange(0, 5.5, 0.5)]
    prof += [(5.0 + t, np.array([40.0 * t, 0.0])) for t in np.arange(0.5, 5.5, 0.5)]
    assert step0.longest_stable(prof) == pytest.approx(5.0, abs=0.5)


def test_occupancy_share_is_not_moved_by_a_fragmented_track():
    """Splitting one long track into three must not change the occupancy split."""
    import fleet
    whole = pd.concat([track(1, [(10, 10)] * 30, cls=2), track(2, [(50, 50)] * 10, cls=3)])
    split = whole.copy()
    split.loc[split.track_id == 1, "track_id"] = [1] * 10 + [8] * 10 + [9] * 10
    assert fleet.frame_shares(whole).mean().equals(fleet.frame_shares(split).mean())
    # both classes present for 10 frames, then the car alone for 20: (10*.5 + 20*1)/30
    assert fleet.frame_shares(whole).mean()[2] == pytest.approx(0.833, abs=0.01)


def test_short_track_filter_never_touches_the_occupancy_share():
    """min_track_seconds is by-track noise rejection; it must not delete frame evidence."""
    import fleet
    df = pd.concat([track(1, [(10, 10)] * 30, cls=2), track(2, [(50, 50)] * 2, cls=3)])
    assert fleet.track_share(df, 0.5).index.tolist() == [2]        # the 0.2 s track is dropped
    assert 3 in fleet.frame_shares(df).mean().index                # but still counted here


def test_id_inflation_spots_a_handed_off_track():
    """One vehicle that loses its id and picks up a new one must read as a re-issue."""
    import fleet
    a = track(1, [(100, 100 - 4 * i) for i in range(10)], dt=0.1)
    b = track(2, [(100, 60 - 4 * i) for i in range(10)], t0=1.05, dt=0.1)  # same spot, 0.05 s later
    ids, stitched, ratio = fleet.id_inflation(pd.concat([a, b]))
    assert (ids, stitched) == (2, 1)
    # a vehicle appearing far away is a different vehicle, not a re-issue
    far = track(3, [(900, 900)] * 10, t0=1.05, dt=0.1)
    assert fleet.id_inflation(pd.concat([a, far]))[1] == 2
