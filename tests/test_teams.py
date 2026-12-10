import numpy as np
import supervision as sv

from hoopvision.teams import TeamClassifier, count_teams, team_colour


def _frame_and_boxes():
    frame = np.full((240, 480, 3), 35, dtype=np.uint8)
    frame[30:160, 30:110] = (210, 60, 45)    # blue kit
    frame[30:160, 330:410] = (40, 60, 210)   # red kit
    boxes = np.array(
        [[30, 30, 110, 160], [330, 30, 410, 160], [30, 40, 110, 170], [330, 40, 410, 170]],
        dtype=np.float32,
    )
    detections = sv.Detections(
        xyxy=boxes,
        confidence=np.ones(len(boxes), dtype=np.float32),
        class_id=np.zeros(len(boxes), dtype=int),
    )
    return frame, detections


def test_classifier_separates_two_jersey_colours():
    frame, detections = _frame_and_boxes()
    classifier = TeamClassifier(warmup_frames=1)
    for _ in range(4):
        classifier.observe(frame, detections)
    classifier.fit()
    assert classifier.ready
    labels = classifier.predict(frame, detections)
    assert labels[0] == labels[2]
    assert labels[1] == labels[3]
    assert labels[0] != labels[1]


def test_unknown_before_fit():
    frame, detections = _frame_and_boxes()
    classifier = TeamClassifier()
    labels = classifier.predict(frame, detections)
    assert (labels == -1).all()


def test_helpers():
    assert count_teams([0, 1, 1, -1]) == {"team_a": 1, "team_b": 2, "unknown": 1}
    assert team_colour(0) != team_colour(1)
    assert team_colour(-1) == (200, 200, 200)
