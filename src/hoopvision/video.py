"""Video writers backed by FFmpeg."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def probe_fps(path: str | Path) -> float:
    """Read a video's frame rate, falling back to 30 for unusual files."""
    capture = cv2.VideoCapture(str(path))
    try:
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        capture.release()
    return fps if fps > 0 else 30.0


def probe_size(path: str | Path) -> tuple[int, int]:
    """Read a video's frame width and height in pixels."""
    capture = cv2.VideoCapture(str(path))
    try:
        return (
            int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        capture.release()


class FFmpegWriter:
    """Stream BGR frames to an H.264 MP4 file."""

    def __init__(self, path: str | Path, width: int, height: int, fps: float) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not on PATH. Install it and try again.")
        self.path = str(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> FFmpegWriter:  # noqa: PYI034
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.3f}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            self.path,
        ]
        self._proc = subprocess.Popen(command, stdin=subprocess.PIPE)
        return self

    def write(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("writer is not open")
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, expected {self.width}x{self.height}"
            )
        self._proc.stdin.write(frame.astype(np.uint8).tobytes())

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        code = self._proc.wait()
        if code != 0 and exc_type is None:
            raise RuntimeError(f"ffmpeg exited with code {code}")
