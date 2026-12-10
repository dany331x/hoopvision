"""Live game mode: analyse a stream, show it in a browser, record and log it.

The reader thread keeps only the newest frame, so a slow model never builds a
delay. The result is served as MJPEG on localhost, written to MP4 if asked, and
logged as JSON lines with court positions for each tracked player.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .analyzer import FrameAnalyzer
from .config import PipelineConfig
from .court import CourtCalibration
from .video import FFmpegWriter, open_capture, probe_fps

INDEX_HTML = """<!doctype html>
<meta charset="utf-8"><title>HoopVision Live</title>
<style>
 body{margin:0;background:#111;color:#eee;font:14px system-ui;text-align:center}
 img{max-width:100%;height:auto;margin-top:12px;border:1px solid #333}
 p{color:#999}
</style>
<h2>HoopVision Live</h2>
<img src="/stream" alt="live stream">
<p>Player boxes, IDs, team colours, and the court map update as the game runs.</p>
"""


class FrameGrabber:
    """Read a stream in a thread and keep only the newest frame."""

    def __init__(
        self,
        source: str | int,
        reconnect: float = 2.0,
        pace_fps: float = 0.0,
        stop_at_end: bool = False,
    ) -> None:
        self.source = source
        self.reconnect = reconnect
        self.pace_fps = float(pace_fps)
        self.stop_at_end = stop_at_end
        self.reads = 0
        self.dropped = 0
        self.finished = threading.Event()
        self._consumed = 0
        self._latest: tuple[np.ndarray, float, int] | None = None
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._capture: cv2.VideoCapture | None = None

    def start(self) -> FrameGrabber:
        self._open()
        self._thread.start()
        return self

    def _open(self) -> None:
        if self._capture is not None:
            self._capture.release()
        self._capture = open_capture(self.source)

    def _loop(self) -> None:
        failures = 0
        interval = 1.0 / self.pace_fps if self.pace_fps > 0 else 0.0
        next_due = time.perf_counter()
        while not self._stop.is_set():
            if self._capture is None or not self._capture.isOpened():
                self._open()
                failures += 1
                time.sleep(min(10.0, self.reconnect * failures))
                continue
            ok, frame = self._capture.read()
            if not ok:
                if self.stop_at_end:
                    self.finished.set()
                    with self._condition:
                        self._condition.notify_all()
                    return
                failures += 1
                print(f"stream lost, reconnecting in {self.reconnect:.0f}s", file=sys.stderr)
                self._open()
                time.sleep(self.reconnect)
                continue
            failures = 0
            if interval:
                next_due += interval
                wait = next_due - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            with self._condition:
                # Count only frames that were replaced before the consumer saw them.
                if self._latest is not None and self._latest[2] > self._consumed:
                    self.dropped += 1
                self.reads += 1
                self._latest = (frame, time.perf_counter(), self.reads)
                self._condition.notify_all()

    def read(self, after: int = 0, timeout: float = 0.5) -> tuple[np.ndarray, float, int] | None:
        """Return the newest unseen frame, or None after the timeout."""
        deadline = time.perf_counter() + timeout
        with self._condition:
            while self._latest is None or self._latest[2] <= after:
                left = deadline - time.perf_counter()
                if left <= 0 or self._stop.is_set():
                    return None
                self._condition.wait(left)
            self._consumed = self._latest[2]
            return self._latest

    def stop(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._capture is not None:
            self._capture.release()
        self._thread.join(timeout=2.0)


class MjpegServer:
    """Serve the annotated frames as MJPEG on 127.0.0.1."""

    def __init__(self, port: int, quality: int = 70) -> None:
        self.port = int(port)
        self.quality = int(quality)
        self._condition = threading.Condition()
        self._jpeg: bytes | None = None
        self._seq = 0
        self.clients = 0
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    def publish(self, frame: np.ndarray) -> None:
        if self.clients <= 0:
            return
        ok, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if not ok:
            return
        with self._condition:
            self._jpeg = buffer.tobytes()
            self._seq += 1
            self._condition.notify_all()

    def _wait(self, last: int, timeout: float = 1.0) -> tuple[bytes, int] | None:
        deadline = time.perf_counter() + timeout
        with self._condition:
            while self._seq <= last:
                left = deadline - time.perf_counter()
                if left <= 0:
                    return None
                self._condition.wait(left)
            return self._jpeg, self._seq

    def _handler(self) -> type[BaseHTTPRequestHandler]:
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/stream"):
                    self._stream()
                else:
                    body = INDEX_HTML.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                last = 0
                server.clients += 1
                try:
                    while True:
                        item = server._wait(last)
                        if item is None:
                            continue
                        jpeg, last = item
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(jpeg)
                        self.wfile.write(b"\r\n")
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                finally:
                    server.clients -= 1

        return Handler

    def start(self) -> bool:
        try:
            self._server = ThreadingHTTPServer(("127.0.0.1", self.port), self._handler())
        except OSError as error:
            print(f"warning: no live viewer: {error}", file=sys.stderr)
            return False
        self._server.daemon_threads = True
        self.port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()


class JsonlLog:
    """One JSON object per sampled frame, with court positions in metres."""

    def __init__(self, path: str | Path, every: int = 5) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.every = max(1, int(every))
        # Line buffering means a reader sees rows while the game is still running.
        self._file = self.path.open("w", encoding="utf-8", buffering=1)

    def write(self, frame_index: int, seconds: float, analyzer: FrameAnalyzer) -> None:
        if frame_index % self.every:
            return
        row = {
            "t": round(seconds, 2),
            "frame": frame_index,
            "players": analyzer.players,
            "on_court": analyzer.calibration is not None,
            "tracks": [
                {"id": spot.track_id, "x": round(spot.x, 2), "y": round(spot.y, 2), "team": spot.team}
                for spot in analyzer.last_spots
            ],
        }
        self._file.write(json.dumps(row) + "\n")

    def close(self) -> None:
        self._file.close()


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(fraction * (len(ordered) - 1)))
    return ordered[index]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoopvision-live",
        description="Analyse a live stream and serve the annotated frames on localhost.",
    )
    parser.add_argument("source", help="RTSP/HTTP URL, camera index, or video file")
    parser.add_argument("-c", "--calibration", help="floor calibration JSON")
    parser.add_argument("--port", type=int, default=8090, help="MJPEG viewer port (default: 8090)")
    parser.add_argument("--no-viewer", action="store_true", help="do not serve the MJPEG stream")
    parser.add_argument("--out", help="record the annotated stream to this MP4 or stream URL")
    parser.add_argument("--jsonl", help="write per-frame court positions to this file")
    parser.add_argument("--every", type=int, default=5, help="log one frame in N (default: 5)")
    parser.add_argument("--seconds", type=float, default=None, help="stop after N seconds")
    parser.add_argument("--confidence", type=float, default=0.35, help="detector threshold")
    parser.add_argument("--realtime", action="store_true", help="pace a file source to its frame rate")
    parser.add_argument("--no-half", action="store_true", help="run the detector in FP32")
    parser.add_argument("--no-compile", action="store_true", help="skip torch.compile at start-up")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source: str | int = args.source
    if source.isdigit():
        source = int(source)
    elif not Path(source).exists() and "://" not in str(source):
        print(f"error: input not found: {source}", file=sys.stderr)
        return 2

    calibration = None
    if args.calibration:
        try:
            calibration = CourtCalibration.from_file(args.calibration)
        except (OSError, ValueError) as error:
            print(f"error: bad calibration: {error}", file=sys.stderr)
            return 2

    is_file = isinstance(source, str) and Path(source).is_file()
    frame_rate = probe_fps(source) if is_file else 30.0
    config = PipelineConfig(
        confidence=args.confidence,
        minimap=calibration is not None,
        batch=1,
        stride=1,
        half=not args.no_half,
        torch_compile=not args.no_compile,
    )
    analyzer = FrameAnalyzer(config, calibration, frame_rate=frame_rate)

    viewer = MjpegServer(args.port)
    if not args.no_viewer and viewer.start():
        print(f"viewer   {viewer.url} (open in a browser)")
    log = JsonlLog(args.jsonl, args.every) if args.jsonl else None
    grabber = FrameGrabber(
        source,
        pace_fps=frame_rate if (is_file and args.realtime) else 0.0,
        stop_at_end=is_file,
    ).start()

    start = time.perf_counter()
    last = 0
    latency: list[float] = []
    writer: FFmpegWriter | None = None
    try:
        while True:
            item = grabber.read(last, timeout=0.5)
            elapsed = time.perf_counter() - start
            if args.seconds is not None and elapsed >= args.seconds:
                break
            if item is None:
                if grabber.finished.is_set():
                    break
                continue
            frame, grabbed_at, last = item
            fps_now = analyzer.frames / max(1e-6, elapsed)
            annotated = analyzer.process(frame, fps_now)
            if args.out and writer is None:
                writer = FFmpegWriter(
                    args.out, annotated.shape[1], annotated.shape[0], frame_rate
                )
                writer.__enter__()
            if writer is not None:
                writer.write(annotated)
            viewer.publish(annotated)
            if log is not None:
                log.write(analyzer.frames, elapsed, analyzer)
            latency.append((time.perf_counter() - grabbed_at) * 1000.0)
            if len(latency) % 30 == 0:
                print(
                    f"frames {analyzer.frames:5d}   {fps_now:5.1f} fps   "
                    f"latency {_percentile(latency[-60:], 0.5):5.0f} ms p50   "
                    f"dropped {grabber.dropped}",
                    flush=True,
                )
    except KeyboardInterrupt:
        pass
    finally:
        grabber.stop()
        viewer.stop()
        if writer is not None:
            writer.__exit__(None, None, None)
        if log is not None:
            log.close()

    elapsed = max(1e-6, time.perf_counter() - start)
    print()
    print(f"read     {grabber.reads} frames")
    print(f"analysed {analyzer.frames} frames in {elapsed:.1f}s ({analyzer.frames / elapsed:.1f} fps)")
    print(f"latency  {_percentile(latency, 0.5):.0f} ms p50, {_percentile(latency, 0.95):.0f} ms p95")
    print(f"dropped  {grabber.dropped} stale frames")
    if args.out:
        print(f"output   {args.out}")
    if args.jsonl:
        print(f"log      {args.jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
