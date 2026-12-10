import pytest

from hoopvision.court import COURT_WIDTH, CourtCalibration

IMAGE = ((470, 480), (470, 415), (470, 615), (1000, 420), (1040, 630))
COURT = ((14.0, 7.5), (14.0, 15.0), (14.0, 0.0), (28.0, 15.0), (28.0, 0.0))


@pytest.fixture()
def calibration():
    return CourtCalibration(IMAGE, COURT)


def test_landmarks_project_near_their_court_points(calibration):
    for image_point, court_point in zip(IMAGE, COURT):
        got = calibration.to_court(image_point)
        assert got[0] == pytest.approx(court_point[0], abs=1.5)
        assert got[1] == pytest.approx(court_point[1], abs=1.5)


def test_round_trip(calibration):
    image_point = calibration.to_image((20.0, 7.5))
    court_point = calibration.to_court(image_point)
    assert court_point[0] == pytest.approx(20.0, abs=0.5)
    assert court_point[1] == pytest.approx(7.5, abs=0.5)


def test_contains(calibration):
    inside = calibration.to_image((15.0, 7.0))
    assert calibration.contains(inside)
    assert not calibration.contains((5000.0, 5000.0))


def test_width_constant():
    assert COURT_WIDTH == 15.0


def test_needs_four_points():
    with pytest.raises(ValueError):
        CourtCalibration(((0, 0), (1, 0), (1, 1)), ((0, 0), (1, 0), (1, 1)))
