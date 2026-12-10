"""Repeated shot actions, signatures, and short play patterns."""

from .cli import analyze_team, main
from .espn import (
    Game,
    Team,
    completed_games,
    fetch_plays,
    fetch_schedule,
    fetch_teams,
    load_games,
    resolve_team,
    season_label,
)
from .habits import (
    NOTE,
    Shot,
    after_timeout_shots,
    build_report,
    format_league,
    format_team,
    habit_rows,
    shot_family,
    shot_from_play,
    signature_action,
    team_shots,
    team_timeouts,
)

__all__ = [
    "NOTE",
    "Game",
    "Shot",
    "Team",
    "after_timeout_shots",
    "analyze_team",
    "build_report",
    "completed_games",
    "fetch_plays",
    "fetch_schedule",
    "fetch_teams",
    "format_league",
    "format_team",
    "habit_rows",
    "load_games",
    "main",
    "resolve_team",
    "season_label",
    "shot_family",
    "shot_from_play",
    "signature_action",
    "team_shots",
    "team_timeouts",
]
