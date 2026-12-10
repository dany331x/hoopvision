"""Team assignment from jersey colour, without manual labels.

The classifier samples the torso of every tracked player during a warm-up
window, then splits those colours into two clusters. A light k-means is
enough because the camera sees two uniform sets.

Only a small grid of torso pixels is converted to CIELAB. A full torso crop is
about 40x more pixels for the same mean colour, so this drops the cost of a
frame from a few milliseconds to a fraction of one.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np
import supervision as sv

TEAM_COLORS = (
    (240, 201, 76),  # cyan (BGR)
    (133, 37, 247),  # magenta (BGR)
)
UNKNOWN_COLOR = (200, 200, 200)

# Pixels sampled from each torso; 48 keeps the mean stable and the cost flat.
SAMPLE_PIXELS = 48


def _torso_crop(frame: np.ndarray, box: np.ndarray) -> np.ndarray | None:
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in box)
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 8:
        return None
    left = int(max(0, x1 + bw * 0.28))
    right = int(min(width, x2 - bw * 0.28))
    top = int(max(0, y1 + bh * 0.18))
    bottom = int(min(height, y1 + bh * 0.5))
    if right - left < 3 or bottom - top < 3:
        return None
    return frame[top:bottom, left:right]


def _mean_lab(crop: np.ndarray) -> np.ndarray | None:
    rows, cols = crop.shape[:2]
    step = max(1, int(np.sqrt(rows * cols / SAMPLE_PIXELS)))
    small = np.ascontiguousarray(crop[::step, ::step])
    if small.size < 3:
        return None
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    brightness = lab[:, 0]
    saturation = np.linalg.norm(lab[:, 1:] - 128.0, axis=1)
    keep = (brightness > 35) & (brightness < 235) & (saturation > 8)
    if keep.sum() < 6:
        return None
    return lab[keep].mean(axis=0)


class TeamClassifier:
    """Two-cluster jersey colour classifier."""

    def __init__(self, warmup_frames: int = 60) -> None:
        self.warmup_frames = warmup_frames
        self._samples: list[np.ndarray] = []
        self._centroids: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self._centroids is not None

    def observe(self, frame: np.ndarray, players: sv.Detections) -> None:
        if self.ready or len(players) == 0:
            return
        for box in players.xyxy:
            crop = _torso_crop(frame, box)
            if crop is None:
                continue
            colour = _mean_lab(crop)
            if colour is not None:
                self._samples.append(colour)

    def fit(self) -> None:
        if len(self._samples) < 8:
            return
        data = np.asarray(self._samples, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        _, _, centres = cv2.kmeans(data, 2, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        # Put lighter kit first so labels stay stable across runs.
        centres = centres[np.argsort(centres[:, 0])]
        self._centroids = centres

    def predict(self, frame: np.ndarray, players: sv.Detections) -> np.ndarray:
        if not self.ready or len(players) == 0:
            return np.full(len(players), -1, dtype=int)
        labels = np.full(len(players), -1, dtype=int)
        for i, box in enumerate(players.xyxy):
            crop = _torso_crop(frame, box)
            if crop is None:
                continue
            colour = _mean_lab(crop)
            if colour is None:
                continue
            distance = np.linalg.norm(self._centroids - colour, axis=1)
            labels[i] = int(np.argmin(distance))
        return labels


def team_colour(team: int) -> tuple[int, int, int]:
    if 0 <= team < len(TEAM_COLORS):
        return TEAM_COLORS[team]
    return UNKNOWN_COLOR


def count_teams(labels: Sequence[int]) -> dict[str, int]:
    known = [label for label in labels if label >= 0]
    return {
        "team_a": sum(1 for label in known if label == 0),
        "team_b": sum(1 for label in known if label == 1),
        "unknown": len(labels) - len(known),
    }
