"""Team, schedule, and play-by-play data from public ESPN endpoints."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..net import get_json

ESPN = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


@dataclass(frozen=True, slots=True)
class Team:
    id: str
    abbreviation: str
    name: str


@dataclass(frozen=True, slots=True)
class Game:
    id: str
    date: str
    opponent: str
    home: bool
    team_score: int | None
    opponent_score: int | None


def fetch_teams() -> list[Team]:
    data = get_json(f"{ESPN}/teams")
    items = data["sports"][0]["leagues"][0]["teams"]
    teams = []
    for item in items:
        raw = item["team"]
        teams.append(
            Team(
                id=str(raw["id"]),
                abbreviation=raw.get("abbreviation") or raw["displayName"][:3].upper(),
                name=raw.get("displayName") or raw.get("name") or raw["abbreviation"],
            )
        )
    return sorted(teams, key=lambda team: team.abbreviation)


def resolve_team(token: str, teams: list[Team]) -> Team:
    needle = token.strip().lower()
    for team in teams:
        if needle in {team.id.lower(), team.abbreviation.lower(), team.name.lower()}:
            return team
    for team in teams:
        if needle and needle in team.name.lower():
            return team
    raise ValueError(f"unknown team: {token}")


def fetch_schedule(team_id: str, season: int | None = None) -> dict[str, Any]:
    params = {"season": season} if season is not None else None
    return get_json(f"{ESPN}/teams/{team_id}/schedule", params=params)


def season_label(schedule: dict[str, Any]) -> str:
    season = schedule.get("season") or schedule.get("requestedSeason") or {}
    return str(season.get("displayName") or season.get("year") or "")


def _score(competitor: dict[str, Any]) -> int | None:
    score = competitor.get("score") or {}
    value = score.get("value") if isinstance(score, dict) else score
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def completed_games(schedule: dict[str, Any], team_id: str) -> list[Game]:
    games: list[Game] = []
    for event in schedule.get("events") or []:
        competition = (event.get("competitions") or [{}])[0]
        status = (competition.get("status") or event.get("status") or {}).get("type") or {}
        if not status.get("completed"):
            continue
        season_type = event.get("seasonType") or {}
        if season_type.get("id") not in (None, "2"):
            continue
        competitors = competition.get("competitors") or []
        mine = next(
            (
                item
                for item in competitors
                if str((item.get("team") or {}).get("id")) == str(team_id)
            ),
            None,
        )
        if mine is None:
            continue
        other = next((item for item in competitors if item is not mine), None)
        opponent = ""
        if other is not None:
            opponent = (other.get("team") or {}).get("abbreviation") or (
                other.get("team") or {}
            ).get("displayName", "")
        games.append(
            Game(
                id=str(event["id"]),
                date=str(event.get("date") or ""),
                opponent=str(opponent),
                home=(mine.get("homeAway") == "home"),
                team_score=_score(mine),
                opponent_score=_score(other) if other is not None else None,
            )
        )
    games.sort(key=lambda game: game.date, reverse=True)
    return games


def load_games(
    team_id: str, season: int | None, limit: int
) -> tuple[list[Game], str]:
    schedule = fetch_schedule(team_id, season)
    games = completed_games(schedule, team_id)
    label = season_label(schedule)
    if not games and season is None:
        year = (schedule.get("season") or {}).get("year")
        if year:
            schedule = fetch_schedule(team_id, int(year) - 1)
            games = completed_games(schedule, team_id)
            label = season_label(schedule)
    return games[:limit], label


def fetch_plays(game_id: str) -> list[dict[str, Any]]:
    data = get_json(f"{ESPN}/summary", params={"event": game_id})
    return data.get("plays") or []
