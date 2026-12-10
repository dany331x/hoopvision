"""End-to-end video analysis: detect, track, classify teams, render."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .court import (
    CourtCalibration,
    clamp_to_court,
    foot_point,
    on_court_mask,
    plausible_person_mask,
)
from .detector import Detector
from .minimap import CourtMinimap, MapPlayer
from .render import build_dashboard, draw_ball, draw_hud, draw_players
from .teams import TeamClassifier, count_teams
from .video import FFmpegWriter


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


class BasketballPipeline:
    """Runs the full stack on a video file."""

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config.validated()
        self.detector = Detector(confidence=config.confidence)

    def run(
        self,
        source: str | Path,
        output: str | Path,
        calibration: CourtCalibration | None = None,
        progress: Callable[[float], None] | None = None,
    ) -> RunStats:
        source = str(source)
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            raise FileNotFoundError(f"cannot open video: {source}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 30.0)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError(f"video has no usable frames: {source}")

        from .tracker import PlayerTracker

        tracker = PlayerTracker(frame_rate=round(fps))
        teams = TeamClassifier(warmup_frames=self.config.team_warmup_frames)
        minimap = None
        if calibration is not None and self.config.minimap:
            minimap = CourtMinimap(
                width=self.config.minimap_width,
                height=self.config.minimap_height,
                trail_length=self.config.trail_length,
            )

        output = str(output)
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        frame_index = 0
        team_labels: list[int] = []
        on_court = 0
        player_total = 0

        out_height = height + (minimap.height if minimap is not None else 0)
        with FFmpegWriter(output, width, out_height, fps) as writer:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if self.config.max_frames is not None and frame_index >= self.config.max_frames:
                    break

                players, ball = self.detector.detect(frame)
                if calibration is not None:
                    players = players[on_court_mask(players.xyxy, calibration)]
                else:
                    players = players[plausible_person_mask(players.xyxy)]
                teams.observe(frame, players)
                tracked = tracker.update(players)
                if tracked.tracker_id is not None:
                    tracked = tracked[tracked.tracker_id >= 0]
                labels = teams.predict(frame, tracked)
                team_labels.extend(int(v) for v in labels if v >= 0)

                if (
                    not teams.ready
                    and frame_index >= self.config.team_warmup_frames
                    and self.config.team_warmup_frames > 0
                ):
                    teams.fit()

                draw_players(frame, tracked, labels)
                draw_ball(frame, ball)

                show_map = minimap is not None and calibration is not None
                if show_map:
                    spots: list[MapPlayer] = []
                    for i, box in enumerate(tracked.xyxy):
                        if not calibration.contains(foot_point(box)):
                            continue
                        x, y = clamp_to_court(*calibration.to_court(foot_point(box)))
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
                    ball_spot = None
                    if len(ball) and calibration.contains(foot_point(ball.xyxy[0])):
                        candidate = clamp_to_court(*calibration.to_court(foot_point(ball.xyxy[0])))
                        if any(
                            np.hypot(candidate[0] - spot.x, candidate[1] - spot.y) < 3.0
                            for spot in spots
                        ):
                            ball_spot = candidate
                    on_court = len(spots)
                else:
                    on_court = len(tracked)
                player_total += on_court

                current_fps = (frame_index + 1) / max(1e-6, time.perf_counter() - start)
                position = "on court" if calibration is not None else "in frame"
                draw_hud(frame, frame_index, on_court, current_fps, position)
                if show_map and minimap is not None and calibration is not None:
                    frame_map = minimap.render(spots, ball_spot)
                    team_a_now = int((labels == 0).sum())
                    team_b_now = int((labels == 1).sum())
                    output_frame = build_dashboard(
                        frame,
                        frame_map,
                        on_court,
                        team_a_now,
                        team_b_now,
                        frame_index,
                        current_fps,
                        position.upper(),
                    )
                else:
                    output_frame = frame
                writer.write(output_frame)
                frame_index += 1
                if progress is not None and total:
                    progress(min(1.0, frame_index / total), desc="Analysing frames")

        capture.release()
        seconds = time.perf_counter() - start
        counts = count_teams(team_labels)
        return RunStats(
            frames=frame_index,
            seconds=round(seconds, 2),
            fps=round(frame_index / seconds, 1) if seconds else 0.0,
            players=on_court,
            players_mean=round(player_total / frame_index, 2) if frame_index else 0.0,
            team_a=counts["team_a"],
            team_b=counts["team_b"],
            output=output,
        )
