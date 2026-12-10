"""Court calibration and geometry.

A calibration is a set of image points with their court coordinates in metres.
The homography they define projects a player's feet into the drawn court.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# FIBA court, in metres.
COURT_LENGTH = 28.0
COURT_WIDTH = 15.0
THREE_POINT_RADIUS = 6.75
BASKET_INSET = 1.575
FREE_THROW_DISTANCE = 5.8
KEY_WIDTH = 4.9
CIRCLE_RADIUS = 1.8


@dataclass(frozen=True)
class CourtCalibration:
    """Image points paired with their court coordinates."""

    image_points: tuple[tuple[float, float], ...]
    court_points: tuple[tuple[float, float], ...]
    name: str = "custom"
    notes: str = ""
    floor_polygon: tuple[tuple[float, float], ...] = ()
    _to_court: np.ndarray = field(init=False, repr=False)
    _to_image: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(self.image_points) != len(self.court_points):
            raise ValueError("image_points and court_points must have the same length")
        if len(self.image_points) < 4:
            raise ValueError("calibration needs at least four points")
        image = np.asarray(self.image_points, dtype=np.float32)
        court = np.asarray(self.court_points, dtype=np.float32)
        if image.shape[1:] != (2,) or court.shape[1:] != (2,):
            raise ValueError("calibration points must be [x, y] pairs")
        homography, _ = cv2.findHomography(image, court, 0)
        if homography is None:
            raise ValueError("calibration points are degenerate")
        if self.floor_polygon and len(self.floor_polygon) < 3:
            raise ValueError("floor_polygon needs at least three points")
        object.__setattr__(self, "image_points", tuple((float(x), float(y)) for x, y in image))
        object.__setattr__(self, "court_points", tuple((float(x), float(y)) for x, y in court))
        object.__setattr__(
            self,
            "floor_polygon",
            tuple((float(x), float(y)) for x, y in self.floor_polygon),
        )
        object.__setattr__(self, "_to_court", homography)
        object.__setattr__(self, "_to_image", np.linalg.inv(homography))

    @classmethod
    def from_file(cls, path: str | Path) -> CourtCalibration:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if "image_points" not in data or "court_points" not in data:
            raise ValueError(f"{path} needs 'image_points' and 'court_points'")
        return cls(
            image_points=tuple(tuple(float(v) for v in p) for p in data["image_points"]),
            court_points=tuple(tuple(float(v) for v in p) for p in data["court_points"]),
            name=str(data.get("name", Path(path).stem)),
            notes=str(data.get("notes", "")),
            floor_polygon=tuple(
                tuple(float(v) for v in p) for p in data.get("floor_polygon", [])
            ),
        )

    def to_court(self, point: tuple[float, float]) -> tuple[float, float]:
        src = np.asarray([[point]], dtype=np.float32)
        x, y = cv2.perspectiveTransform(src, self._to_court)[0, 0]
        return float(x), float(y)

    def to_image(self, point: tuple[float, float]) -> tuple[float, float]:
        src = np.asarray([[point]], dtype=np.float32)
        x, y = cv2.perspectiveTransform(src, self._to_image)[0, 0]
        return float(x), float(y)

    def contains(self, point: tuple[float, float], margin: float = 0.5) -> bool:
        if self.floor_polygon:
            polygon = np.asarray(self.floor_polygon, dtype=np.float32)
            if cv2.pointPolygonTest(polygon, point, False) < 0:
                return False
        x, y = self.to_court(point)
        return -margin <= x <= COURT_LENGTH + margin and -margin <= y <= COURT_WIDTH + margin


def foot_point(box: np.ndarray) -> tuple[float, float]:
    """Centre of the bottom edge of a bounding box."""
    x1, _, x2, y2 = (float(v) for v in box)
    return (x1 + x2) / 2.0, y2


def clamp_to_court(x: float, y: float) -> tuple[float, float]:
    """Clamp a position to the court rectangle."""
    return (
        float(np.clip(x, 0.2, COURT_LENGTH - 0.2)),
        float(np.clip(y, 0.2, COURT_WIDTH - 0.2)),
    )


def plausible_person_mask(boxes: np.ndarray) -> np.ndarray:
    """Reject boxes that cannot be a standing person, used when there is no calibration."""
    keep = []
    for box in boxes:
        x1, y1, x2, y2 = (float(v) for v in box)
        width, height = x2 - x1, y2 - y1
        keep.append(height >= 55 and width > 0 and 0.12 <= width / height <= 0.9)
    return np.asarray(keep, dtype=bool)


def on_court_mask(boxes: np.ndarray, calibration: CourtCalibration) -> np.ndarray:
    """Keep people that stand on the visible floor, not in the stands.

    Spectators behind the advertising boards can project onto the floor, so a
    small height check removes most of them.
    """
    keep = []
    plausible = plausible_person_mask(boxes)
    for box, ok in zip(boxes, plausible):
        if not ok:
            keep.append(False)
            continue
        keep.append(calibration.contains(foot_point(box), margin=0.0))
    return np.asarray(keep, dtype=bool)
