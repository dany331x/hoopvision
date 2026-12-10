"""Runtime configuration for the analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    """Settings that control detection, tracking, and rendering."""

    confidence: float = 0.35
    device: str = "auto"
    minimap: bool = True
    max_frames: int | None = None
    team_warmup_frames: int = 60
    trail_length: int = 20
    minimap_width: int = 460
    minimap_height: int = 300

    def validated(self) -> PipelineConfig:
        if not 0.01 <= self.confidence <= 0.99:
            raise ValueError("confidence must be between 0.01 and 0.99")
        if self.max_frames is not None and self.max_frames < 1:
            raise ValueError("max_frames must be at least 1")
        if self.team_warmup_frames < 0:
            raise ValueError("team_warmup_frames cannot be negative")
        return self
