"""Frame annotation and minimap compositing."""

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
    x, y = origin
    w, h = size
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), HUD_BG, -1)
    return cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)


def draw_hud(frame: np.ndarray, frame_index: int, players: int, fps: float) -> None:
    frame[:] = draw_panel(frame, (16, 16), (300, 74), 0.62)
    cv2.putText(frame, "HOOPVISION", (30, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"frame {frame_index:04d}   on court {players}   {fps:4.1f} fps",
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
    # Tiny ball boxes are real; large ones are usually shirt numbers or logos.
    if not 3 <= max(width, height) <= 60:
        return
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    radius = int(min(10, max(4, max(width, height) / 2)))
    cv2.circle(frame, (cx, cy), radius + 2, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), radius, (20, 120, 245), -1, cv2.LINE_AA)


def build_dashboard(
    frame: np.ndarray,
    minimap: np.ndarray,
    on_court: int,
    team_a: int,
    team_b: int,
    frame_index: int,
    fps: float,
) -> np.ndarray:
    """Place the video on top and a stats band with the map below."""
    height, width = frame.shape[:2]
    map_h, map_w = minimap.shape[:2]
    canvas = np.zeros((height + map_h, width, 3), dtype=np.uint8)
    canvas[:height] = frame
    canvas[height:] = HUD_BG
    canvas[height : height + map_h, 16 : 16 + map_w] = minimap

    x = 16 + map_w + 36
    y0 = height + 34
    cv2.putText(canvas, "ON COURT", (x, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, str(on_court), (x, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT, 2, cv2.LINE_AA)

    x2 = x + 120
    cv2.putText(canvas, "TEAM A", (x2, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, str(team_a), (x2, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, team_colour(0), 2, cv2.LINE_AA)

    x3 = x2 + 120
    cv2.putText(canvas, "TEAM B", (x3, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, str(team_b), (x3, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, team_colour(1), 2, cv2.LINE_AA)

    x4 = x3 + 130
    cv2.putText(canvas, "FRAME", (x4, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{frame_index:04d}", (x4, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TEXT, 2, cv2.LINE_AA)

    x5 = x4 + 120
    cv2.putText(canvas, "FPS", (x5, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.42, MUTED, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{fps:.0f}", (x5, y0 + 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, TEXT, 2, cv2.LINE_AA)

    footer = "RF-DETR Nano  ·  ByteTrack  ·  calibrated floor"
    cv2.putText(
        canvas,
        footer,
        (x, height + map_h - 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        MUTED,
        1,
        cv2.LINE_AA,
    )
    return canvas
