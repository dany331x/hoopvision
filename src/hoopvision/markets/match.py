"""Match the same proposition across venues.

NBA team markets are matched by (team, market type, season). That is exact:
"Will Boston win the 2027 Pro Basketball Finals?" and "Will Boston Celtics win
the 2027 NBA Finals?" both map to BOS / champion / 2027.

Other markets fall back to a strict token overlap, which is why the scanner
labels every cross-venue pair with a score.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .models import Market
from .teams import find_team

STOPWORDS = frozenset(
    [
        "will", "win", "the", "a", "an", "of", "in", "to", "for", "be", "before",
        "after", "by", "on", "at", "is", "it", "this", "that", "yes", "no", "market",
        "any",
    ]
)
SEASON = re.compile(r"\b(20\d\d)\b")


def normalize(text: str) -> str:
    lowered = text.lower().replace("'s", "s").replace("’s", "s")
    cleaned = re.sub(r"[^a-z0-9]+", " ", lowered)
    return re.sub(r"\s+", " ", cleaned).strip()


def find_kind(text: str) -> str:
    lowered = normalize(text)
    if "conference" in lowered:
        if "west" in lowered:
            return "conf_west"
        if "east" in lowered:
            return "conf_east"
        return "conference"
    if "playoff" in lowered:
        return "playoffs"
    if "finals" in lowered or "champion" in lowered or "championship" in lowered:
        return "champion"
    if "series" in lowered:
        return "series"
    if re.search(r"\bgame\s+\d", lowered):
        return "game"
    return "other"


def find_season(text: str) -> str:
    years = SEASON.findall(text)
    return max(years) if years else ""


def tokens(text: str) -> frozenset[str]:
    return frozenset(word for word in normalize(text).split() if word not in STOPWORDS)


def similarity(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def annotate(market: Market) -> Market:
    """Fill subject, kind, and season from the question text."""
    subject = find_team(normalize(market.question))
    return replace(
        market,
        subject=subject,
        kind=find_kind(market.question),
        season=find_season(market.question),
    )


def annotate_all(markets: list[Market]) -> list[Market]:
    return [annotate(market) for market in markets]


def key(market: Market) -> tuple[str, str, str]:
    return market.subject, market.kind, market.season


def is_team_market(market: Market) -> bool:
    return bool(market.subject) and market.kind != "other" and bool(market.season)


def pair_markets(
    polymarket: list[Market], kalshi: list[Market], min_score: float = 0.82
) -> list[tuple[Market, Market, float]]:
    """Return (polymarket, kalshi, score) for the same proposition."""
    pairs: list[tuple[Market, Market, float]] = []
    used: set[str] = set()
    by_key: dict[tuple[str, str, str], list[Market]] = {}
    for market in kalshi:
        if is_team_market(market):
            by_key.setdefault(key(market), []).append(market)

    for left in polymarket:
        if is_team_market(left):
            for right in by_key.get(key(left), []):
                if right.market_id in used:
                    continue
                used.add(right.market_id)
                pairs.append((left, right, 1.0))
                break
            continue
        best: tuple[Market, float] | None = None
        for right in kalshi:
            if right.market_id in used or is_team_market(right):
                continue
            if find_season(right.question) != find_season(left.question):
                continue
            score = similarity(left.question, right.question)
            if score >= min_score and (best is None or score > best[1]):
                best = (right, score)
        if best is not None:
            used.add(best[0].market_id)
            pairs.append((left, best[0], best[1]))
    return pairs
