"""End-to-end video analysis: detect, track, classify teams, render."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .analyzer import FrameAnalyzer
from .config import PipelineConfig
from .court import CourtCalibration
from .video import FFmpegWriter, open_capture


@dataclass
class RunStats:
    frames: int
    seconds: float
    fps: float
    players: int
    players_mean: float
    team_a: int
    team_b: int
    output: str


class _Prefetcher:
    """Read and decode ahead in a thread, so decode overlaps with the model."""

    def __init__(self, capture: cv2.VideoCapture, size: int, stride: int = 1) -> None:
        self._capture = capture
        self._size = max(1, int(size))
        self._stride = max(1, int(stride))
        self._queue: queue.Queue[list[np.ndarray]] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)

    def start(self) -> _Prefetcher:
        self._thread.start()
        return self

    def _read(self) -> None:
        index = 0
        while not self._stop.is_set():
            batch: list[np.ndarray] = []
            while len(batch) < self._size:
                ok, frame = self._capture.read()
                if not ok:
                    break
                if self._stride > 1 and index % self._stride:
                    index += 1
                    continue
                index += 1
                batch.append(frame)
            if not batch:
                break
            while not self._stop.is_set():
                try:
                    self._queue.put(batch, timeout=0.2)
                    break
                except queue.Full:
                    continue
        self._done.set()

    def __iter__(self) -> Iterator[list[np.ndarray]]:
        while True:
            try:
                batch = self._queue.get(timeout=0.2)
            except queue.Empty:
                if self._done.is_set() and self._queue.empty():
                    return
                continue
            if not batch:
                return
            yield batch

    def close(self) -> None:
        self._stop.set()


class BasketballPipeline:
    """Runs the full stack on a video file."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config.validated()

    def run(
        self,
        source: str | Path,
        output: str | Path,
        calibration: CourtCalibration | None = None,
        progress: Callable[[float], None] | None = None,
    ) -> RunStats:
        source = str(source)
        capture = open_capture(source)
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video: {source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError(f"video has no usable frames: {source}")

        analyzer = FrameAnalyzer(self.config, calibration, frame_rate=fps)
        stride = self.config.stride
        output = str(output)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        expected = max(1, total // stride) if total else 0
        limit = self.config.max_frames

        out_height = height
        if analyzer.minimap is not None:
            out_height += analyzer.minimap.height

        def elapsed_fps() -> float:
            return (analyzer.frames + 1) / max(1e-6, time.perf_counter() - start)

        def tick() -> None:
            if progress is not None and expected:
                progress(min(1.0, analyzer.frames / expected), desc="Analysing frames")

        batch_size = min(self.config.batch, analyzer.detector.batch_size)
        prefetcher = _Prefetcher(capture, batch_size, stride)
        try:
            with FFmpegWriter(
                output, width, out_height, fps / stride, preset=self.config.encoder_preset
            ) as writer:
                prefetcher.start()
                for batch in prefetcher:
                    detections = analyzer.detector.detect_batch(batch)
                    for frame, found in zip(batch, detections):
                        if limit is not None and analyzer.frames >= limit:
                            break
                        writer.write(analyzer.process(frame, elapsed_fps(), found))
                        tick()
                    if limit is not None and analyzer.frames >= limit:
                        break
        finally:
            prefetcher.close()
            capture.release()

        seconds = time.perf_counter() - start
        return RunStats(
            frames=analyzer.frames,
            seconds=round(seconds, 2),
            fps=round(analyzer.frames / seconds, 1) if seconds else 0.0,
            players=analyzer.players,
            players_mean=analyzer.players_mean,
            team_a=analyzer.team_a,
            team_b=analyzer.team_b,
            output=output,
        )
