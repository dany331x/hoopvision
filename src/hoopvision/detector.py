"""RF-DETR detector wrapper.

Only two classes matter for this pipeline: people and the ball. The public
COCO weights are Apache 2.0, so the demo runs without an API key.
"""

from __future__ import annotations

import numpy as np
import supervision as sv

PERSON_NAMES = ("person",)
BALL_NAMES = ("sports ball",)

# COCO category ids used when the model does not expose class names.
PERSON_INDEX = 1
BALL_INDEX = 37


class Detector:
    """Thin wrapper around a pre-trained RF-DETR Nano model."""

    def __init__(self, confidence: float = 0.35) -> None:
        from rfdetr import RFDETRNano

        self.confidence = float(confidence)
        self.model = RFDETRNano()
        names = getattr(self.model, "class_names", None)
        self.class_names = [str(name) for name in names] if names else []
        try:
            self._predictor = self.model.inference()
        except Exception:  # noqa: BLE001 - fall back to the plain model
            self._predictor = None

    def _class_mask(self, detections: sv.Detections, wanted: tuple[str, ...], index: int) -> np.ndarray:
        if "class_name" in detections.data:
            names = np.asarray(detections.data["class_name"]).astype(str)
            return np.isin(names, wanted)
        if self.class_names and detections.class_id is not None:
            ids = np.asarray(detections.class_id)
            if ids.size and ids.max() < len(self.class_names):
                names = np.asarray(self.class_names)[ids]
                return np.isin(names, wanted)
        return np.asarray(detections.class_id) == index

    def detect(self, frame: np.ndarray) -> tuple[sv.Detections, sv.Detections]:
        """Return player detections and at most one ball detection."""
        source = self._predictor if self._predictor is not None else self.model
        raw = source.predict(frame, threshold=self.confidence)
        if not isinstance(raw, sv.Detections):
            raw = sv.Detections.from_inference(raw)
        if raw.class_id is None or len(raw) == 0:
            empty = sv.Detections.empty()
            return empty, empty
        players = raw[self._class_mask(raw, PERSON_NAMES, PERSON_INDEX)]
        balls = raw[self._class_mask(raw, BALL_NAMES, BALL_INDEX)]
        if len(balls):
            widths = balls.xyxy[:, 2] - balls.xyxy[:, 0]
            heights = balls.xyxy[:, 3] - balls.xyxy[:, 1]
            longest = np.maximum(widths, heights)
            balls = balls[(longest >= 3) & (longest <= 60)]
        if len(balls) > 1:
            order = np.argsort(balls.confidence)[::-1]
            balls = balls[order[:1]]
        return players, balls
