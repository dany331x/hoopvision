import numpy as np
import pytest

from hoopvision.court import (
    COURT_WIDTH,
    CourtCalibration,
    clamp_to_court,
    plausible_person_mask,
)

IMAGE = ((600, 510), (890, 494), (1050, 418), (1150, 650))
COURT = ((14.0, 7.5), (22.2, 7.5), (28.0, 15.0), (28.0, 0.0))


@pytest.fixture()
def calibration():
    return CourtCalibration(IMAGE, COURT)


def test_calibration_points_map_exactly(calibration):
    for image_point, court_point in zip(IMAGE, COURT):
        got = calibration.to_court(image_point)
        assert got[0] == pytest.approx(court_point[0], abs=0.01)
        assert got[1] == pytest.approx(court_point[1], abs=0.01)


def test_round_trip(calibration):
    image_point = calibration.to_image((20.0, 7.5))
    court_point = calibration.to_court(image_point)
    assert court_point[0] == pytest.approx(20.0, abs=1e-4)
    assert court_point[1] == pytest.approx(7.5, abs=1e-4)


def test_contains(calibration):
    inside = calibration.to_image((15.0, 7.0))
    assert calibration.contains(inside)
    assert not calibration.contains((5000.0, 5000.0))


def test_floor_polygon_rejects_the_bench():
    calibration = CourtCalibration(
        IMAGE,
        COURT,
        floor_polygon=((0, 408), (1280, 408), (1280, 652), (0, 652)),
    )
    assert calibration.contains((600, 510))
    assert not calibration.contains((600, 700))


def test_clamp_keeps_the_court_rectangle():
    x, y = clamp_to_court(-2.0, 7.5)
    assert x == pytest.approx(0.2)
    assert y == pytest.approx(7.5)
    x, y = clamp_to_court(30.0, 20.0)
    assert x == pytest.approx(27.8)
    assert y == pytest.approx(14.8)


def test_person_filter_rejects_wide_and_short_boxes():
    boxes = np.array(
        [[0, 0, 40, 120], [0, 0, 120, 40], [0, 0, 20, 20]],
        dtype=np.float32,
    )
    assert plausible_person_mask(boxes).tolist() == [True, False, False]


def test_width_constant():
    assert COURT_WIDTH == 15.0


def test_needs_four_points():
    with pytest.raises(ValueError):
        CourtCalibration(((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 0), (1, 1)))
