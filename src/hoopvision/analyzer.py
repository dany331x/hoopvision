"""One frame through the stack, shared by the file pipeline and the live runner."""

from __future__ import annotations

import numpy as np

from .config import PipelineConfig
from .court import (
    CourtCalibration,
    clamp_to_court,
    foot_point,
    on_court_mask,
    plausible_person_mask,
)
from .detector import shared_detector
from .minimap import CourtMinimap, MapPlayer
from .render import Dashboard, draw_ball, draw_hud, draw_players
from .teams import TeamClassifier
from .tracker import PlayerTracker


class FrameAnalyzer:
    """Detect, track, classify, and draw a single frame."""

    def __init__(
        self,
        config: PipelineConfig,
        calibration: CourtCalibration | None = None,
        frame_rate: float = 30.0,
    ) -> None:
        self.config = config.validated()
        self.calibration = calibration
        self.detector = shared_detector(
            confidence=self.config.confidence,
            half=self.config.half,
            compile=self.config.torch_compile,
            batch_size=self.config.batch,
        )
        self.tracker = PlayerTracker(frame_rate=max(1, round(frame_rate)))
        self.teams = TeamClassifier(warmup_frames=self.config.team_warmup_frames)
        self.minimap = None
        if calibration is not None and self.config.minimap:
            self.minimap = CourtMinimap(
                width=self.config.minimap_width,
                height=self.config.minimap_height,
                trail_length=self.config.trail_length,
            )
        self.dashboard: Dashboard | None = None
        self.frames = 0
        self.on_court_total = 0
        self.team_a = 0
        self.team_b = 0
        self.players = 0
        self.last_spots: list[MapPlayer] = []

    def _prepare(self, width: int, height: int) -> None:
        if self.dashboard is not None or self.minimap is None:
            return
        self.dashboard = Dashboard(width, height, self.minimap.width, self.minimap.height)

    def process(
        self,
        frame: np.ndarray,
        fps: float = 0.0,
        detections: tuple[object, object] | None = None,
    ) -> np.ndarray:
        """Return the annotated frame, or the dashboard when a map is active."""
        height, width = frame.shape[:2]
        self._prepare(width, height)
        players, ball = detections if detections is not None else self.detector.detect(frame)
        if self.calibration is not None:
            players = players[on_court_mask(players.xyxy, self.calibration)]
        else:
            players = players[plausible_person_mask(players.xyxy)]
        self.teams.observe(frame, players)
        tracked = self.tracker.update(players)
        if tracked.tracker_id is not None:
            tracked = tracked[tracked.tracker_id >= 0]
        labels = self.teams.predict(frame, tracked)
        self.team_a += int((labels == 0).sum())
        self.team_b += int((labels == 1).sum())

        if (
            not self.teams.ready
            and self.frames >= self.config.team_warmup_frames
            and self.config.team_warmup_frames > 0
        ):
            self.teams.fit()

        draw_players(frame, tracked, labels)
        draw_ball(frame, ball)

        spots: list[MapPlayer] = []
        ball_spot = None
        if self.minimap is not None and self.calibration is not None:
            calibration = self.calibration
            for i, box in enumerate(tracked.xyxy):
                point = foot_point(box)
                if not calibration.contains(point):
                    continue
                x, y = clamp_to_court(*calibration.to_court(point))
                spots.append(
                    MapPlayer(
                        track_id=int(tracked.tracker_id[i])
                        if tracked.tracker_id is not None
                        else i,
                        x=x,
                        y=y,
                        team=int(labels[i]) if i < len(labels) else -1,
                    )
                )
            if len(ball) and calibration.contains(foot_point(ball.xyxy[0])):
                candidate = clamp_to_court(*calibration.to_court(foot_point(ball.xyxy[0])))
                if any(np.hypot(candidate[0] - s.x, candidate[1] - s.y) < 3.0 for s in spots):
                    ball_spot = candidate
        self.last_spots = spots
        self.players = len(spots) if self.minimap is not None else len(tracked)
        self.on_court_total += self.players

        position = "ON COURT" if self.calibration is not None else "IN FRAME"
        draw_hud(frame, self.frames, self.players, fps, position.lower())
        if self.minimap is not None and self.dashboard is not None:
            frame_map = self.minimap.render(spots, ball_spot)
            output = self.dashboard.compose(
                frame,
                frame_map,
                self.players,
                int((labels == 0).sum()),
                int((labels == 1).sum()),
                self.frames,
                fps,
                position,
            )
        else:
            output = frame
        self.frames += 1
        return output

    @property
    def players_mean(self) -> float:
        return round(self.on_court_total / self.frames, 2) if self.frames else 0.0
