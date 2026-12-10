"""Video capture and FFmpeg writers, for files and live streams."""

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


def open_capture(source: str | int) -> cv2.VideoCapture:
    """Open a file, an RTSP/HTTP stream, or a camera index with a one-frame buffer."""
    target: str | int = source
    if isinstance(source, str) and source.isdigit():
        target = int(source)
    capture = cv2.VideoCapture(target)
    # Keep only the newest frame on live sources; a deep buffer adds latency.
    try:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except cv2.error:  # not every backend supports this property
        pass
    return capture


def _stream_format(target: str) -> str | None:
    lower = target.lower()
    if lower.startswith(("rtmp://", "rtmps://")):
        return "flv"
    if lower.startswith(("srt://", "udp://")):
        return "mpegts"
    if lower.endswith(".m3u8"):
        return "hls"
    return None


class FFmpegWriter:
    """Stream BGR frames to H.264, either a file or a live URL."""

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        preset: str = "ultrafast",
        crf: int = 23,
    ) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is not on PATH. Install it and try again.")
        self.path = str(path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.preset = preset
        self.crf = int(crf)
        self._proc: subprocess.Popen[bytes] | None = None

    def _command(self) -> list[str]:
        target = self.path
        live = _stream_format(target)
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
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
        ]
        if live is None:
            command += ["-movflags", "+faststart"]
        else:
            command += ["-f", live, "-tune", "zerolatency", "-g", str(max(1, round(self.fps)))]
        command.append(target)
        return command

    def __enter__(self) -> FFmpegWriter:  # noqa: PYI034
        self._proc = subprocess.Popen(self._command(), stdin=subprocess.PIPE)
        return self

    def write(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("writer is not open")
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(
                f"frame is {frame.shape[1]}x{frame.shape[0]}, expected {self.width}x{self.height}"
            )
        self._proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin is not None:
            self._proc.stdin.close()
        code = self._proc.wait()
        if code != 0 and exc_type is None:
            raise RuntimeError(f"ffmpeg exited with code {code}")
