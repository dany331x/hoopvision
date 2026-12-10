"""Frame annotation and minimap compositing.

The dashboard used to allocate a new 1280x1020 canvas and redraw every label
on every frame. It now keeps one canvas and one pre-drawn band, so a frame
only copies pixels and writes the five numbers that change.
"""

from __future__ import annotations

import cv2
import numpy as np
import supervision as sv

from .teams import team_colour

HUD_BG = (18, 18, 22)
TEXT = (240, 240, 240)
MUTED = (160, 160, 160)


def draw_panel(
    frame: np.ndarray,
    origin: tuple[int, int],
    size: tuple[int, int],
    alpha: float = 0.82,
) -> np.ndarray:
    """Darken one rectangle in place. Only the rectangle is copied and blended."""
    x, y = origin
    w, h = size
    height, width = frame.shape[:2]
    x2, y2 = min(width, x + w), min(height, y + h)
    if x2 <= x or y2 <= y:
        return frame
    roi = frame[y:y2, x:x2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (x2 - x, y2 - y), HUD_BG, -1)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)
    return frame


def draw_hud(
    frame: np.ndarray, frame_index: int, players: int, fps: float, label: str = "on court"
) -> None:
    draw_panel(frame, (16, 16), (330, 74), 0.62)
    cv2.putText(frame, "HOOPVISION", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"frame {frame_index:04d}   {label} {players}   {fps:4.1f} fps",
        (30, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        MUTED,
        1,
        cv2.LINE_AA,
    )


def draw_players(frame: np.ndarray, players: sv.Detections, teams: np.ndarray) -> None:
    for i, box in enumerate(players.xyxy):
        x1, y1, x2, y2 = (int(v) for v in box)
        team = int(teams[i]) if i < len(teams) else -1
        colour = team_colour(team)
        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)
        track_id = int(players.tracker_id[i]) if players.tracker_id is not None else i
        label = f"P{track_id}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 8, y1), colour, -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, max(10, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (20, 20, 20),
            1,
            cv2.LINE_AA,
        )


def draw_ball(frame: np.ndarray, ball: sv.Detections) -> None:
    if len(ball) == 0:
        return
    x1, y1, x2, y2 = (float(v) for v in ball.xyxy[0])
    width, height = x2 - x1, y2 - y1
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    radius = int(min(10, max(4, max(width, height) / 2)))
    cv2.circle(frame, (cx, cy), radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (20, 120, 245), -1, cv2.LINE_AA)


class Dashboard:
    """Fixed-size video plus stats band, drawn into one reused canvas."""

    def __init__(self, video_width: int, video_height: int, map_width: int, map_height: int) -> None:
        self.video_width = int(video_width)
        self.video_height = int(video_height)
        self.map_width = int(map_width)
        self.map_height = int(map_height)
        self.width = self.video_width
        self.height = self.video_height + self.map_height
        self.canvas = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        self._map_origin = (16, self.video_height)
        self._stats_x = 16 + self.map_width + 36
        self._stats_y = self.video_height + 34
        self._band = self._build_band()

    def _build_band(self) -> np.ndarray:
        band = np.zeros((self.map_height, self.width, 3), dtype=np.uint8)
        band[:] = HUD_BG
        x, y0 = self._stats_x, 34
        labels = (
            ("TEAM A", 120),
            ("TEAM B", 240),
            ("FRAME", 370),
            ("FPS", 490),
        )
        for text, offset in labels:
            cv2.putText(
                band,
                text,
                (x + offset, y0),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                MUTED,
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            band,
            "RF-DETR Nano  ·  ByteTrack",
            (x, self.map_height - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            MUTED,
            1,
            cv2.LINE_AA,
        )
        return band

    def compose(
        self,
        frame: np.ndarray,
        minimap: np.ndarray | None,
        on_court: int,
        team_a: int,
        team_b: int,
        frame_index: int,
        fps: float,
        position_label: str = "ON COURT",
    ) -> np.ndarray:
        canvas = self.canvas
        canvas[: self.video_height] = frame[: self.video_height, : self.video_width]
        canvas[self.video_height :] = self._band
        if minimap is not None:
            x, y = self._map_origin
            canvas[y : y + self.map_height, x : x + self.map_width] = minimap[
                : self.map_height, : self.map_width
            ]
        x, y0 = self._stats_x, self._stats_y
        cv2.putText(
            canvas, position_label, (x, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA
        )
        cv2.putText(
            canvas, str(on_court), (x, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT, 2, cv2.LINE_AA
        )
        cv2.putText(
            canvas,
            str(team_a),
            (x + 120, y0 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            team_colour(0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            str(team_b),
            (x + 240, y0 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            team_colour(1),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"{frame_index:04d}",
            (x + 370, y0 + 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            TEXT,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas, f"{fps:.0f}", (x + 490, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT, 2, cv2.LINE_AA
        )
        return canvas
