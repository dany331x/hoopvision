"""Player tracking with ByteTrack."""

from __future__ import annotations

import supervision as sv
from trackers import ByteTrackTracker


class PlayerTracker:
    """Assign stable IDs to player boxes."""

    def __init__(self, frame_rate: int = 30) -> None:
        self.tracker = ByteTrackTracker(
            frame_rate=max(1.0, float(frame_rate)),
            track_activation_threshold=0.25,
            high_conf_det_threshold=0.45,
            minimum_consecutive_frames=2,
        )

    def update(self, players: sv.Detections) -> sv.Detections:
        if len(players) == 0:
            return players
        tracked = self.tracker.update(players)
        if tracked is None or len(tracked) == 0 or tracked.tracker_id is None:
            return sv.Detections.empty()
        return tracked[tracked.tracker_id != None]
