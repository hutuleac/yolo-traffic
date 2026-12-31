import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "eval"))
from eval import score  # noqa: E402


def test_score_separates_hits_duplicates_and_false_boxes():
    points = [[50, 50, "m"], [250, 50, "c"], [450, 50, "x"]]
    boxes = [[30, 30, 70, 70],      # the scooter
             [32, 30, 72, 70],      # the same scooter again
             [600, 30, 640, 70],    # nothing there
             [430, 30, 470, 70]]    # ignored region
    assert score(boxes, points, (0, 0, 1000, 100)) == dict(
        hit=1, miss=1, dup=1, false=1, scooter_hit=1, scooters=1)


def test_detector_args_merge_overlapping_boxes_and_select_the_nms_head():
    """Without both settings one truck arrives as a truck box and a car box."""
    import process
    import track
    args = track.detector_args(process.load_config())
    # without end2end=False YOLO26 loads its end-to-end head, which ignores iou
    assert (args["agnostic_nms"], args["iou"], args["end2end"]) == (True, 0.5, False)


def test_track_score_counts_fragments_and_merged_vehicles():
    from tracks import score_tracks
    # vehicle a is split over ids 1 and 2; id 2 then jumps onto vehicle b; c is never tracked
    points = [[0, "a", 10, 10], [15, "a", 10, 10], [30, "b", 100, 10], [30, "c", 500, 10]]
    boxes = {0: [(1, [0, 0, 20, 20])], 15: [(2, [0, 0, 20, 20])], 30: [(2, [90, 0, 110, 20])]}
    assert score_tracks(boxes, points) == dict(points=4, covered=3, vehicles=2, ids=3, merges=1)


def test_sweep_rule_rejects_a_setting_that_merges_more_vehicles():
    import sweep
    r = lambda ids, merges: dict(points=100, covered=90, vehicles=10, ids=ids, merges=merges,
                                 per_frame=30.0, all_ids=ids * 10)
    greedy, honest = {"match_thresh": 0.99}, {"match_thresh": 0.95}
    results = [(sweep.CURRENT, r(20, 1)), (greedy, r(10, 4)), (honest, r(15, 1))]
    assert sweep.choose(results)[0] == honest
