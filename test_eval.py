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


def test_tracker_is_told_to_merge_overlapping_boxes_across_classes():
    """Without both settings one truck arrives as a truck box and a car box."""
    import process
    import track
    args = track.detector_args(process.load_config())
    assert (args["agnostic_nms"], args["iou"]) == (True, 0.6)
