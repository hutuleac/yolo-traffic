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


def test_passing_beyond_the_end_of_a_line_is_not_a_crossing():
    """LINE ends at x=200; a vehicle at x=500 crosses only its extension."""
    df = track(1, [(500, 60), (500, 90), (500, 130)])
    counts = analyze.line_crossings(df, {"stop_bar": LINE})["stop_bar"]
    assert (counts["a_to_b"], counts["b_to_a"]) == (0, 0)


def test_jitter_on_the_stop_bar_counts_one_net_crossing_at_most():
    wobble = track(1, [(100, 98), (100, 102), (100, 98), (100, 102), (100, 98)])
    through = track(2, [(50, 98), (50, 102), (50, 98), (50, 102), (50, 130)])
    counts = analyze.line_crossings(pd.concat([wobble, through]), {"stop_bar": LINE})["stop_bar"]
    assert (counts["a_to_b"], counts["b_to_a"]) == (1, 0)
    assert analyze.flow_series(pd.concat([wobble, through]), {"stop_bar": LINE}).sum() == 1


def test_queue_wait_counts_a_vehicle_that_waits_then_drives_off():
    """10 s stopped at y=20, then away at 20 px per 0.2 s. The wait is the stop, not the exit."""
    box = [[0, 0], [200, 0], [200, 200], [0, 200]]
    df = track(1, [(100, 20)] * 51 + [(100, 20 + 20 * i) for i in range(1, 9)])
    waits = analyze.queue_waits(df, box, max_travel=1.0)
    # 10 s still, plus the two exit steps (40 px) still within one box height
    assert waits[1] == pytest.approx(10.4, abs=0.05)


def test_no_tracks_gives_an_empty_flow_not_a_crash():
    empty = track(1, [(0, 0)]).iloc[0:0]
    assert analyze.flow_series(empty, {"stop_bar": LINE}).sum() == 0


def test_gate_does_not_pass_when_drift_could_not_be_measured():
    import step0
    assert step0.verdict(peak=0.0, unmeasured=0, pairs=20) == "PASS"
    assert step0.verdict(peak=50.0, unmeasured=0, pairs=20) == "FAIL"
    assert step0.verdict(peak=0.0, unmeasured=15, pairs=20) == "FAIL"
    assert step0.verdict(peak=0.0, unmeasured=0, pairs=0) == "FAIL"


def test_no_cycle_is_reported_when_nothing_repeats():
    """One burst, or random traffic, has no period; the old argmax still returned one."""
    t = np.arange(0, 600)
    burst = pd.Series(np.where(t < 60, 8, 0), index=t)
    noise = pd.Series(np.random.default_rng(0).poisson(2, len(t)), index=t)
    assert analyze.signal_cycle(burst) is None
    assert analyze.signal_cycle(noise) is None
