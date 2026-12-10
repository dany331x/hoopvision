"""Tests for play parsing, habits, and report building (no network)."""

from __future__ import annotations

from hoopvision.plays import (
    Game,
    Shot,
    Team,
    after_timeout_shots,
    build_report,
    completed_games,
    format_league,
    format_team,
    habit_rows,
    resolve_team,
    shot_family,
    shot_from_play,
    signature_action,
)
from hoopvision.plays.cli import main as plays_main


def play(
    type_text: str,
    team: str = "2",
    made: bool = False,
    text: str = "",
    points: int = 0,
    shooting: bool = True,
) -> dict:
    return {
        "team": {"id": team},
        "type": {"text": type_text},
        "shootingPlay": shooting,
        "scoringPlay": made,
        "text": text,
        "scoreValue": points,
    }


def test_shot_family_groups_actions() -> None:
    assert shot_family("Pullup Jump Shot") == "jumper"
    assert shot_family("Driving Floating Bank Jump Shot") == "jumper"
    assert shot_family("Driving Layup Shot") == "layup"
    assert shot_family("Alley Oop Dunk Shot") == "dunk"
    assert shot_family("Turnaround Hook Shot") == "hook"
    assert shot_family("Tip Shot") == "putback"
    assert shot_family("Layup Shot Putback") == "putback"
    assert shot_family("Free Throw - 1 of 2") is None
    assert shot_family("") is None


def test_shot_from_play_reads_make_three_and_assist() -> None:
    shot = shot_from_play(
        play(
            "Jump Shot",
            made=True,
            points=3,
            text="Jayson Tatum makes 25-foot three point jumper (Derrick White assists)",
        ),
        "2",
    )
    assert shot is not None
    assert shot.action == "Jump Shot"
    assert shot.family == "jumper"
    assert shot.made and shot.three and shot.assisted
    assert shot_from_play(play("Jump Shot"), "1") is None
    assert shot_from_play(play("Free Throw - 1 of 2", made=True, points=1), "2") is None
    assert shot_from_play(play("Jump Shot", shooting=False), "2") is None


def test_habit_rows_penalizes_a_missing_game() -> None:
    steady = [Shot("Pullup Jump Shot", "jumper", True, False, False)] * 2
    sparse = [Shot("Step Back Jump Shot", "jumper", True, False, False)]
    rows = habit_rows([steady, steady, steady, [*steady, *sparse]])
    by_action = {row["action"]: row for row in rows}
    pullup = by_action["Pullup Jump Shot"]
    assert pullup["games"] == 4
    assert pullup["per_game"] == 2.0
    assert pullup["cv"] == 0.0
    assert pullup["score"] == 1.0
    step = by_action["Step Back Jump Shot"]
    assert step["games"] == 1
    assert step["score"] == 0.0


def test_completed_games_filters_and_reads_the_team_side() -> None:
    schedule = {
        "season": {"displayName": "2026-27"},
        "events": [
            {
                "id": "1",
                "date": "2026-12-01T00:00Z",
                "seasonType": {"id": "2"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"id": "2", "abbreviation": "BOS"},
                                "score": {"value": 111},
                            },
                            {
                                "homeAway": "away",
                                "team": {"id": "1", "abbreviation": "ATL"},
                                "score": {"value": 97},
                            },
                        ],
                    }
                ],
            },
            {
                "id": "2",
                "date": "2026-12-03T00:00Z",
                "seasonType": {"id": "2"},
                "competitions": [
                    {
                        "status": {"type": {"completed": False}},
                        "competitors": [],
                    }
                ],
            },
            {
                "id": "3",
                "date": "2026-10-01T00:00Z",
                "seasonType": {"id": "1"},
                "competitions": [
                    {
                        "status": {"type": {"completed": True}},
                        "competitors": [
                            {
                                "homeAway": "home",
                                "team": {"id": "2", "abbreviation": "BOS"},
                                "score": {"value": 100},
                            },
                            {
                                "homeAway": "away",
                                "team": {"id": "1", "abbreviation": "ATL"},
                                "score": {"value": 90},
                            },
                        ],
                    }
                ],
            },
        ],
    }
    games = completed_games(schedule, "2")
    assert len(games) == 1
    game = games[0]
    assert game.home and game.opponent == "ATL"
    assert game.team_score == 111 and game.opponent_score == 97


def test_build_report_reads_opening_and_after_timeout() -> None:
    team = Team("2", "BOS", "Boston Celtics")
    games = [
        Game("g1", "2026-12-09T00:00Z", "ATL", False, 111, 97),
        Game("g2", "2026-12-06T00:00Z", "DET", False, 117, 103),
    ]
    game_one = [
        {"team": {"id": "2"}, "type": {"text": "Full Timeout"}},
        {"team": {"id": "2"}, "type": {"text": "Substitution"}},
        play("Pullup Jump Shot", made=True, points=2, text="Jaylen Brown makes pullup"),
        play("Pullup Jump Shot", text="Jaylen Brown misses pullup"),
        play("Driving Layup Shot", made=True, points=2, text="Jaylen Brown makes layup"),
    ]
    game_two = [
        {"team": {"id": "2"}, "type": {"text": "Full Timeout"}},
        play("Jump Shot", team="1", made=True, points=3, text="Opponent makes three"),
        play("Driving Layup Shot", made=True, points=2, text="Jaylen Brown makes layup"),
    ]
    report = build_report(team, games, "2026-27", [game_one, game_two])
    assert report["shots"] == 4
    assert report["shots_per_game"] == 2.0
    assert report["opening"]["families"] == {"jumper": 1, "layup": 1}
    assert report["after_timeout"]["timeouts"] == 2
    assert report["after_timeout"]["first_shots"] == 1
    assert report["after_timeout"]["families"] == {"jumper": 1}
    assert report["rim_share"] > 0
    text = format_team(report)
    assert "habits" in text
    assert "after TO" in text


def test_after_timeout_stops_on_a_turnover() -> None:
    plays = [
        {"team": {"id": "2"}, "type": {"text": "Full Timeout"}},
        {"team": {"id": "2"}, "type": {"text": "Lost Ball Turnover"}},
        {"team": {"id": "1"}, "type": {"text": "Lost Ball Turnover"}},
        play("Jump Shot", made=True, points=3, text="Jaylen Brown makes three"),
    ]
    assert after_timeout_shots(plays, "2") == []


def test_cli_rejects_a_one_game_sample(capsys) -> None:
    assert plays_main(["--games", "1"]) == 2
    assert "at least 3" in capsys.readouterr().err


def test_league_output_names_attempt_shares_and_signature_rule() -> None:
    report = {
        "team": {"abbreviation": "BOS"},
        "games": [{}, {}],
        "shots_per_game": 80.0,
        "three_share": 0.4,
        "rim_share": 0.3,
        "signature": {
            "action": "Pullup Jump Shot",
            "per_game": 10.0,
            "cv": 0.2,
            "score": 0.8,
        },
    }
    text = format_league([report])
    assert "shares of shot attempts" in text
    assert "jump shot, layup, or dunk" in text


def test_signature_prefers_a_named_action_over_generic_jump_shot() -> None:
    habits = [
        {
            "action": "Jump Shot",
            "per_game": 26.0,
            "games": 4,
            "score": 0.9,
        },
        {
            "action": "Pullup Jump Shot",
            "per_game": 13.0,
            "games": 4,
            "score": 0.8,
        },
    ]
    assert signature_action(habits, 4)["action"] == "Pullup Jump Shot"
    generic = [habits[0]]
    assert signature_action(generic, 4)["action"] == "Jump Shot"


def test_resolve_team_uses_abbreviation_or_name() -> None:
    teams = [Team("1", "ATL", "Atlanta Hawks"), Team("2", "BOS", "Boston Celtics")]
    assert resolve_team("bos", teams).id == "2"
    assert resolve_team("Celtics", teams).id == "2"
