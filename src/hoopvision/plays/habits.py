"""Turn play-by-play into habits, signatures, and short play patterns."""

from __future__ import annotations

import re
import statistics
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from .espn import Game, Team

RIM_FAMILIES = frozenset({"layup", "dunk", "putback"})
GENERIC_ACTIONS = frozenset({"Jump Shot", "Layup Shot", "Dunk Shot"})
NOTE = (
    "The habit score is presence x (1 - CV), clamped to 0-1. It says how "
    "steadily an action repeats in these games; it is not a forecast. Small "
    "samples move it."
)


def _type_text(play: dict[str, Any]) -> str:
    return " ".join(str((play.get("type") or {}).get("text") or "").split())


def shot_family(type_text: str) -> str | None:
    text = " ".join((type_text or "").lower().split())
    if not text or "free throw" in text:
        return None
    if "putback" in text or "tip" in text:
        return "putback"
    if "dunk" in text:
        return "dunk"
    if "layup" in text or "finger roll" in text or "alley oop" in text:
        return "layup"
    if "hook" in text:
        return "hook"
    if "jump shot" in text or "jumper" in text:
        return "jumper"
    return "other"


@dataclass(frozen=True, slots=True)
class Shot:
    action: str
    family: str
    made: bool
    three: bool
    assisted: bool


def shot_from_play(play: dict[str, Any], team_id: str) -> Shot | None:
    if str((play.get("team") or {}).get("id")) != str(team_id):
        return None
    if not play.get("shootingPlay"):
        return None
    action = _type_text(play)
    family = shot_family(action)
    if family is None:
        return None
    text = str(play.get("text") or "")
    points = play.get("scoreValue") or 0
    try:
        points = int(points)
    except (TypeError, ValueError):
        points = 0
    lowered = text.lower()
    return Shot(
        action=action,
        family=family,
        made=bool(play.get("scoringPlay")),
        three=points == 3 or "three point" in lowered or "three-pointer" in lowered,
        assisted=bool(re.search(r"\([^)]*\bassists?\b[^)]*\)", text, re.IGNORECASE)),
    )


def team_shots(plays: list[dict[str, Any]], team_id: str) -> list[Shot]:
    shots = (shot_from_play(play, team_id) for play in plays)
    return [shot for shot in shots if shot is not None]


def team_timeouts(plays: list[dict[str, Any]], team_id: str) -> int:
    return sum(
        1
        for play in plays
        if "timeout" in _type_text(play).lower()
        and str((play.get("team") or {}).get("id")) == str(team_id)
    )


def after_timeout_shots(plays: list[dict[str, Any]], team_id: str) -> list[Shot]:
    """The first shot of the possession after each team timeout.

    The scan stops at a turnover, a free throw, an opponent shot, another
    timeout, or the end of the period, so a broken possession is not counted.
    """
    shots: list[Shot] = []
    for index, play in enumerate(plays):
        if "timeout" not in _type_text(play).lower():
            continue
        if str((play.get("team") or {}).get("id")) != str(team_id):
            continue
        for later in plays[index + 1 :]:
            kind = _type_text(later).lower()
            if "timeout" in kind or kind.startswith("end"):
                break
            if "turnover" in kind or "steal" in kind:
                break
            if later.get("shootingPlay"):
                shot = shot_from_play(later, team_id)
                if shot is not None:
                    shots.append(shot)
                break
    return shots


def habit_rows(shots_by_game: list[list[Shot]]) -> list[dict[str, Any]]:
    count = len(shots_by_game)
    if count == 0:
        return []
    totals: Counter[str] = Counter()
    families: dict[str, str] = {}
    for shots in shots_by_game:
        for shot in shots:
            totals[shot.action] += 1
            families[shot.action] = shot.family
    rows = []
    for action, total in totals.items():
        per_game = [
            sum(1 for shot in shots if shot.action == action) for shots in shots_by_game
        ]
        mean = sum(per_game) / count
        spread = statistics.pstdev(per_game) if count > 1 else 0.0
        cv = spread / mean if mean else 0.0
        presence = sum(1 for value in per_game if value) / count
        rows.append(
            {
                "action": action,
                "family": families[action],
                "total": total,
                "games": sum(1 for value in per_game if value),
                "per_game": round(mean, 2),
                "cv": round(cv, 3),
                "score": round(presence * max(0.0, 1.0 - min(1.0, cv)), 3),
            }
        )
    rows.sort(
        key=lambda row: (row["score"], row["per_game"], row["total"]), reverse=True
    )
    return rows


def signature_action(
    habits: list[dict[str, Any]], games: int
) -> dict[str, Any] | None:
    """The most repeatable named action, with the generic shots as a fallback."""
    specific = [
        row
        for row in habits
        if row["action"] not in GENERIC_ACTIONS
        and row["per_game"] >= 2.0
        and row["games"] >= 0.8 * games
    ]
    eligible = [
        row
        for row in habits
        if row["per_game"] >= 3.0 and row["games"] >= 0.8 * games
    ]
    pool = specific or eligible or habits
    if not pool:
        return None
    return max(pool, key=lambda row: (row["score"], row["per_game"]))


def _share(part: int, whole: int) -> float:
    return round(part / whole, 3) if whole else 0.0


def build_report(
    team: Team,
    games: list[Game],
    season: str,
    plays_by_game: list[list[dict[str, Any]]],
) -> dict[str, Any]:
    shots_by_game = [team_shots(plays, team.id) for plays in plays_by_game]
    all_shots = [shot for shots in shots_by_game for shot in shots]
    made = [shot for shot in all_shots if shot.made]
    habits = habit_rows(shots_by_game)

    opening: Counter[str] = Counter()
    opening_threes = 0
    for shots in shots_by_game:
        if shots:
            opening[shots[0].family] += 1
            opening_threes += int(shots[0].three)

    timeouts = 0
    late_shots: list[Shot] = []
    for plays in plays_by_game:
        timeouts += team_timeouts(plays, team.id)
        late_shots.extend(after_timeout_shots(plays, team.id))
    late_families = Counter(shot.family for shot in late_shots)
    late_actions = Counter(shot.action for shot in late_shots)
    top_late = late_actions.most_common(1)

    return {
        "team": asdict(team),
        "season": season,
        "games": [asdict(game) for game in games],
        "shots": len(all_shots),
        "shots_per_game": round(len(all_shots) / len(games), 1) if games else 0.0,
        "three_share": _share(sum(1 for shot in all_shots if shot.three), len(all_shots)),
        "rim_share": _share(
            sum(1 for shot in all_shots if shot.family in RIM_FAMILIES),
            len(all_shots),
        ),
        "assist_share": _share(sum(1 for shot in made if shot.assisted), len(made)),
        "habits": habits,
        "signature": signature_action(habits, len(games)),
        "opening": {
            "shots": sum(opening.values()),
            "families": dict(opening.most_common()),
            "threes": opening_threes,
        },
        "after_timeout": {
            "timeouts": timeouts,
            "first_shots": len(late_shots),
            "families": dict(late_families.most_common()),
            "top_action": top_late[0][0] if top_late else None,
            "three_attempts": sum(1 for shot in late_shots if shot.three),
            "three_makes": sum(1 for shot in late_shots if shot.three and shot.made),
            "made": sum(1 for shot in late_shots if shot.made),
        },
    }


def _family_list(families: dict[str, int], total: int | None = None) -> str:
    parts = []
    for family, count in families.items():
        suffix = f"/{total}" if total is not None else ""
        parts.append(f"{family} {count}{suffix}")
    return " · ".join(parts)


def format_team(report: dict[str, Any]) -> str:
    team = report["team"]
    games = report["games"]
    count = len(games)
    noun = "game" if count == 1 else "games"
    lines = [
        (
            f"{team['name']} ({team['abbreviation']}) · {report['season']} · "
            f"last {count} regular-season {noun}"
        )
    ]
    if games:
        lines.append(
            f"games     {count} · {games[0]['date'][:10]} to {games[-1]['date'][:10]}"
        )
    lines.append(
        f"shots     {report['shots']} ({report['shots_per_game']:.1f} per game)"
    )
    lines.append(
        f"style     3PA {report['three_share'] * 100:.1f}% of shots · "
        f"rim {report['rim_share'] * 100:.1f}% · "
        f"assisted {report['assist_share'] * 100:.1f}% of makes"
    )
    signature = report["signature"]
    if signature:
        lines.append(
            f"signature {signature['action']} · {signature['per_game']:.1f} per game "
            f"· {signature['games']}/{count} games · score {signature['score']:.2f}"
        )
    lines.append("")
    lines.append("habits (the same action, game after game)")
    lines.append(
        f"  {'action':<30} {'games':>7} {'per game':>9} {'CV':>6} {'score':>6}"
    )
    shown = 0
    for habit in report["habits"]:
        if habit["per_game"] < 1.0:
            continue
        record = f"{habit['games']}/{count}"
        lines.append(
            f"  {habit['action'][:30]:<30} {record:>7} "
            f"{habit['per_game']:>9.1f} {habit['cv']:>6.2f} {habit['score']:>6.2f}"
        )
        shown += 1
        if shown >= 8:
            break
    if not shown:
        lines.append("  no repeated shot action found")

    opening = report["opening"]
    if opening["shots"]:
        lines.append(
            f"opening   {_family_list(opening['families'])} "
            f"(3PT {opening['threes']}/{opening['shots']})"
        )
    else:
        lines.append("opening   no shot found")

    late = report["after_timeout"]
    if late["first_shots"]:
        lines.append(
            f"after TO  {late['first_shots']} first shots from {late['timeouts']} "
            f"timeouts: {_family_list(late['families'])}"
        )
        if late["top_action"]:
            lines.append(
                f"          top action {late['top_action']} · "
                f"{late['three_attempts']} threes "
                f"({late['three_makes']} made) · {late['made']} made total"
            )
    else:
        lines.append(f"after TO  no first shot found from {late['timeouts']} timeouts")
    lines.append("")
    lines.append(NOTE)
    return "\n".join(lines)


def format_league(reports: list[dict[str, Any]]) -> str:
    lines = [
        "most repeatable action per team",
        "3PA% and rim% are shares of shot attempts, not shooting percentages",
        (
            "signature = named action (not generic jump shot, layup, or dunk) that "
            "averages at least 2 per game in 80% of games, ranked by score"
        ),
        "",
        (
            f"  {'team':<5} {'games':>5} {'shots/g':>7} {'3PA%':>5} {'rim%':>5}  "
            f"{'signature action':<30} {'per game':>8} {'CV':>5} {'score':>5}"
        ),
    ]
    ordered = sorted(
        reports,
        key=lambda report: (
            report["signature"]["score"] if report["signature"] else -1.0
        ),
        reverse=True,
    )
    for report in ordered:
        team = report["team"]["abbreviation"]
        signature = report["signature"]
        if signature:
            lines.append(
                f"  {team:<5} {len(report['games']):>5} "
                f"{report['shots_per_game']:>7.1f} "
                f"{report['three_share'] * 100:>5.1f} "
                f"{report['rim_share'] * 100:>5.1f}  "
                f"{signature['action'][:30]:<30} "
                f"{signature['per_game']:>8.1f} {signature['cv']:>5.2f} "
                f"{signature['score']:>5.2f}"
            )
        else:
            lines.append(
                f"  {team:<5} {len(report['games']):>5} "
                f"{report['shots_per_game']:>7.1f} "
                f"{report['three_share'] * 100:>5.1f} "
                f"{report['rim_share'] * 100:>5.1f}  {'-':<30}"
            )
    lines.append("")
    lines.append(NOTE)
    return "\n".join(lines)
