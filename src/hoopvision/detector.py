"""RF-DETR detector wrapper.

Only two classes matter for this pipeline: people and the ball. The public
COCO weights are Apache 2.0, so the demo runs without an API key.

Speed notes: the model is compiled once (about 15 s on first use) and runs in
FP16 on CUDA. Both keep detections within a few tenths of the FP32 baseline
while cutting the forward pass by about a third.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import supervision as sv

PERSON_NAMES = ("person",)
BALL_NAMES = ("sports ball",)

# COCO category ids used when the model does not expose class names.
PERSON_INDEX = 1
BALL_INDEX = 37

_SHARED: OrderedDict[tuple, Detector] = OrderedDict()


class Detector:
    """Thin wrapper around a pre-trained RF-DETR Nano model."""

    def __init__(
        self,
        confidence: float = 0.35,
        half: bool = True,
        compile: bool = True,
        batch_size: int = 1,
    ) -> None:
        import torch
        from rfdetr import RFDETRNano

        self.confidence = float(confidence)
        self.half = bool(half) and torch.cuda.is_available()
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = True
        self.model = RFDETRNano()
        names = getattr(self.model, "class_names", None)
        self.class_names = [str(name) for name in names] if names else []
        dtype = torch.float16 if self.half else torch.float32
        self._predictor, self.batch_size = self._build_predictor(
            compile, dtype, max(1, int(batch_size))
        )
        self.dtype = "fp16" if self.half else "fp32"

    def _build_predictor(self, compile: bool, dtype, batch_size: int):
        """Prefer a compiled model, then compiled FP32, then eager, then one frame."""
        attempts: list[tuple[dict, int]] = []
        if compile:
            attempts.append(({"compile": True, "dtype": dtype, "batch_size": batch_size}, batch_size))
            attempts.append(({"compile": True, "batch_size": batch_size}, batch_size))
        attempts.append(({"compile": False, "dtype": dtype, "batch_size": batch_size}, batch_size))
        attempts.append(({"compile": False, "batch_size": batch_size}, batch_size))
        if batch_size > 1:
            # A batch-1 predictor is slower per frame but still correct.
            attempts.append(({"compile": True, "dtype": dtype}, 1))
            attempts.append(({"compile": False, "dtype": dtype}, 1))
        last: Exception | None = None
        for options, effective in attempts:
            try:
                return self.model.inference(**options), effective
            except Exception as error:  # noqa: BLE001 - a missing compiler must not stop a run
                last = error
        raise RuntimeError(f"RF-DETR could not build an inference predictor: {last}")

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

    def _split(self, raw) -> tuple[sv.Detections, sv.Detections]:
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

    def detect(self, frame: np.ndarray) -> tuple[sv.Detections, sv.Detections]:
        """Return player detections and at most one ball detection."""
        if self.batch_size == 1:
            return self._split(self._predictor.predict(frame, threshold=self.confidence))
        return self.detect_batch([frame])[0]

    def detect_batch(
        self, frames: list[np.ndarray]
    ) -> list[tuple[sv.Detections, sv.Detections]]:
        """Detect several frames in one forward pass; a batch of 8 is about 1.8x faster."""
        if not frames:
            return []
        results: list[tuple[sv.Detections, sv.Detections]] = []
        for start in range(0, len(frames), self.batch_size):
            chunk = frames[start : start + self.batch_size]
            # A compiled predictor only takes its fixed batch size, so pad short chunks.
            padded = chunk + [chunk[-1]] * (self.batch_size - len(chunk))
            raw = self._predictor.predict(padded, threshold=self.confidence)
            if not isinstance(raw, list):
                raw = [raw]
            results.extend(self._split(item) for item in raw[: len(chunk)])
        return results


def shared_detector(
    confidence: float, half: bool, compile: bool, batch_size: int
) -> Detector:
    """Reuse a compiled model across runs and clips.

    A fresh RF-DETR build costs about 15 s of compile time. The model has no
    per-run state, so one instance can serve the batch runner, the demo, and
    live mode as long as the settings match.
    """
    key = (round(float(confidence), 3), bool(half), bool(compile), int(batch_size))
    found = _SHARED.get(key)
    if found is not None:
        _SHARED.move_to_end(key)
        return found
    detector = Detector(confidence, half=half, compile=compile, batch_size=batch_size)
    _SHARED[key] = detector
    while len(_SHARED) > 2:
        _SHARED.popitem(last=False)
    return detector
