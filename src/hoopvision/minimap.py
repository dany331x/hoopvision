"""Top-down court minimap with player trails."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .court import (
    BASKET_INSET,
    CIRCLE_RADIUS,
    COURT_LENGTH,
    COURT_WIDTH,
    FREE_THROW_DISTANCE,
    KEY_WIDTH,
    THREE_POINT_RADIUS,
)
from .teams import team_colour

FLOOR_BGR = (74, 116, 158)
LINE_BGR = (238, 238, 238)
PANEL_BGR = (24, 26, 32)
DOT_BORDER = (245, 245, 245)


@dataclass
class MapPlayer:
    track_id: int
    x: float
    y: float
    team: int


class CourtMinimap:
    """Draws a full court and the projected player positions."""

    def __init__(
        self,
        width: int = 460,
        height: int = 300,
        trail_length: int = 20,
        trail_grace: int = 6,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.header = 34
        self.supersample = 2
        self._canvas_w = self.width * self.supersample
        self._canvas_h = (self.height - self.header) * self.supersample
        self._pad = 10 * self.supersample
        self._sx = (self._canvas_w - 2 * self._pad) / COURT_LENGTH
        self._sy = (self._canvas_h - 2 * self._pad) / COURT_WIDTH
        self.trails: dict[int, deque[tuple[float, float]]] = {}
        self._teams: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}
        self._frame = 0
        self._trail_length = trail_length
        self._trail_grace = trail_grace
        self._background = self._build_background()

    # ------------------------------------------------------------------ geometry
    def _px(self, x: float, y: float) -> tuple[int, int]:
        return round(self._pad + x * self._sx), round(self._pad + y * self._sy)

    def _pts(self, points: list[tuple[float, float]]) -> np.ndarray:
        return np.asarray([self._px(x, y) for x, y in points], dtype=np.int32)

    def _build_background(self) -> np.ndarray:
        canvas = np.zeros((self._canvas_h, self._canvas_w, 3), dtype=np.uint8)
        canvas[:] = FLOOR_BGR
        thick = max(1, self.supersample)
        white = LINE_BGR
        cv2.rectangle(canvas, self._px(0, 0), self._px(COURT_LENGTH, COURT_WIDTH), white, thick)
        cv2.line(
            canvas,
            self._px(COURT_LENGTH / 2, 0),
            self._px(COURT_LENGTH / 2, COURT_WIDTH),
            white,
            thick,
        )
        cv2.ellipse(
            canvas,
            self._px(COURT_LENGTH / 2, COURT_WIDTH / 2),
            (int(CIRCLE_RADIUS * self._sx), int(CIRCLE_RADIUS * self._sy)),
            0,
            0,
            360,
            white,
            thick,
        )
        for right in (True, False):
            self._draw_end(canvas, right)
        return canvas

    def _draw_end(self, canvas: np.ndarray, right: bool) -> None:
        thick = max(1, self.supersample)
        white = LINE_BGR
        baseline = COURT_LENGTH if right else 0.0
        ft_x = baseline - FREE_THROW_DISTANCE if right else FREE_THROW_DISTANCE
        basket_x = COURT_LENGTH - BASKET_INSET if right else BASKET_INSET
        key_top = (COURT_WIDTH - KEY_WIDTH) / 2
        key_bottom = (COURT_WIDTH + KEY_WIDTH) / 2

        cv2.rectangle(canvas, self._px(ft_x, key_top), self._px(baseline, key_bottom), white, thick)
        cv2.ellipse(
            canvas,
            self._px(ft_x, COURT_WIDTH / 2),
            (int(CIRCLE_RADIUS * self._sx), int(CIRCLE_RADIUS * self._sy)),
            0,
            0,
            360,
            white,
            thick,
        )
        # Three point line: two short lines near the corners and one arc.
        corner_offset = float(
            np.sqrt(THREE_POINT_RADIUS**2 - (COURT_WIDTH / 2 - 0.9) ** 2)
        )
        corner_x = basket_x - corner_offset if right else basket_x + corner_offset
        for y in (0.9, COURT_WIDTH - 0.9):
            cv2.line(canvas, self._px(baseline, y), self._px(corner_x, y), white, thick)
        angles = np.linspace(258.0, 102.0, 90) if right else np.linspace(-78.0, 78.0, 90)
        arc = [
            (
                basket_x + THREE_POINT_RADIUS * np.cos(np.deg2rad(a)),
                COURT_WIDTH / 2 + THREE_POINT_RADIUS * np.sin(np.deg2rad(a)),
            )
            for a in angles
        ]
        cv2.polylines(canvas, [self._pts(arc)], False, white, thick, cv2.LINE_AA)
        cv2.ellipse(
            canvas,
            self._px(basket_x, COURT_WIDTH / 2),
            (int(1.25 * self._sx), int(1.25 * self._sy)),
            0,
            0,
            360,
            white,
            thick,
        )
        cv2.circle(
            canvas,
            self._px(basket_x, COURT_WIDTH / 2),
            max(2, 3 * self.supersample),
            (60, 90, 220),
            -1,
        )

    # ------------------------------------------------------------------ drawing
    def render(self, players: list[MapPlayer], ball: tuple[float, float] | None) -> np.ndarray:
        canvas = self._background.copy()
        self._frame += 1
        for player in players:
            trail = self.trails.setdefault(player.track_id, deque(maxlen=self._trail_length))
            trail.append((player.x, player.y))
            self._teams[player.track_id] = player.team
            self._last_seen[player.track_id] = self._frame

        # Keep a trail for a few missed frames, so short occlusions do not erase it.
        for track_id, trail in self.trails.items():
            if len(trail) > 1:
                faded = tuple(int(c * 0.55) for c in team_colour(self._teams.get(track_id, -1)))
                cv2.polylines(
                    canvas,
                    [self._pts(list(trail))],
                    False,
                    faded,
                    max(1, self.supersample),
                    cv2.LINE_AA,
                )

        for player in players:
            centre = self._px(player.x, player.y)
            radius = 5 * self.supersample
            cv2.circle(canvas, centre, radius, team_colour(player.team), -1, cv2.LINE_AA)
            cv2.circle(canvas, centre, radius, DOT_BORDER, max(1, self.supersample // 2), cv2.LINE_AA)
            cv2.putText(
                canvas,
                str(player.track_id),
                (centre[0] + radius + 2, centre[1] + 3 * self.supersample),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4 * self.supersample,
                DOT_BORDER,
                max(1, self.supersample // 2),
                cv2.LINE_AA,
            )
        if ball is not None:
            cv2.circle(
                canvas, self._px(ball[0], ball[1]), 4 * self.supersample, (20, 120, 245), -1
            )
        for track_id in list(self.trails):
            if self._frame - self._last_seen.get(track_id, 0) > self._trail_grace:
                del self.trails[track_id]
                self._teams.pop(track_id, None)
                self._last_seen.pop(track_id, None)

        panel = cv2.resize(
            canvas, (self.width, self.height - self.header), interpolation=cv2.INTER_AREA
        )
        header = np.zeros((self.header, self.width, 3), dtype=np.uint8)
        header[:] = PANEL_BGR
        cv2.putText(
            header,
            "TACTICAL MAP",
            (12, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            header,
            "full court",
            (self.width - 108, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (150, 150, 150),
            1,
            cv2.LINE_AA,
        )
        return np.vstack([header, panel])
