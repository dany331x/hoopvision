"""hoopvision-plays: find the shot actions that an NBA team repeats."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..net import FetchError
from .espn import (
    Team,
    fetch_plays,
    fetch_teams,
    load_games,
    resolve_team,
)
from .habits import NOTE, build_report, format_league, format_team

MIN_GAMES = 3


def analyze_team(team: Team, season: int | None, games_limit: int) -> dict[str, Any]:
    games, label = load_games(team.id, season, games_limit)
    plays = [fetch_plays(game.id) for game in games]
    return build_report(team, games, label, plays)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoopvision-plays",
        description="Find the shot actions that an NBA team repeats.",
    )
    parser.add_argument(
        "--team",
        default=None,
        help="team abbreviation, name, or ESPN id (default: BOS)",
    )
    parser.add_argument("--all", action="store_true", help="scan all 30 teams")
    parser.add_argument(
        "--games",
        type=int,
        default=10,
        help=f"completed games per team, at least {MIN_GAMES} (default: 10)",
    )
    parser.add_argument(
        "--season",
        type=int,
        default=None,
        help="ESPN season year, the year the season ends (default: current)",
    )
    parser.add_argument(
        "--jobs", type=int, default=4, help="parallel teams for --all (default: 4)"
    )
    parser.add_argument("--json", help="write the full result to this JSON file")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.games < MIN_GAMES:
        print(
            f"error: --games must be at least {MIN_GAMES}; one or two games "
            "cannot show a spread",
            file=sys.stderr,
        )
        return 2
    try:
        teams = fetch_teams()
    except FetchError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.all:
        selected = teams
    else:
        try:
            selected = [resolve_team(args.team or "BOS", teams)]
        except ValueError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    reports: list[dict[str, Any]] = []
    errors: list[str] = []
    if len(selected) == 1:
        try:
            reports.append(analyze_team(selected[0], args.season, args.games))
        except FetchError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = {
                pool.submit(analyze_team, team, args.season, args.games): team
                for team in selected
            }
            for done, future in enumerate(as_completed(futures), start=1):
                team = futures[future]
                try:
                    reports.append(future.result())
                except Exception as error:  # noqa: BLE001 - report one team and continue
                    errors.append(f"{team.abbreviation}: {error}")
                print(
                    f"\rreading teams {done}/{len(selected)}",
                    end="",
                    file=sys.stderr,
                    flush=True,
                )
        print(file=sys.stderr)

    reports.sort(key=lambda report: report["team"]["abbreviation"])
    if not reports:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    if len(reports) == 1:
        print(format_team(reports[0]))
    else:
        print(format_league(reports))
    if errors:
        print("errors", file=sys.stderr)
        for error in errors:
            print(f"  {error}", file=sys.stderr)

    if args.json:
        payload = {
            "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "season": reports[0]["season"],
            "games": args.games,
            "teams": reports,
            "errors": errors,
            "note": NOTE,
        }
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"json      {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
