"""Signals: baskets, cross-venue pairs, and price gaps.

A basket is only reported when the event is provably exhaustive: every NBA team
(or every team in one conference) is listed. A partial list can look cheap and
still lose, so it is skipped. A cross pair needs both legs to win $1.00 total.
"""

from __future__ import annotations

from dataclasses import dataclass

from .fees import fee_for
from .match import normalize, pair_markets
from .models import Event, Market
from .teams import NBA_EAST, NBA_WEST, find_team


@dataclass(frozen=True, slots=True)
class Signal:
    kind: str
    label: str
    legs: tuple[str, ...]
    cost: float
    fees: float
    edge: float
    roi: float
    shares: int
    profit: float

    @property
    def capital(self) -> float:
        return round(self.cost * self.shares, 2)


@dataclass(frozen=True, slots=True)
class Gap:
    label: str
    polymarket: float
    kalshi: float
    gap: float
    detail: str


def _cents(price: float) -> str:
    return f"{price * 100:.1f}c"


def exhaustive(event: Event) -> bool:
    """True when the event lists every possible winner of its league or conference.

    A partial list can look cheap and still lose, so a 15-team list is only
    accepted when the event title names that conference. One team may appear
    once only.
    """
    teams = [
        market.subject or find_team(normalize(market.question)) for market in event.markets
    ]
    if any(not team for team in teams) or len(set(teams)) != len(teams):
        return False
    subjects = set(teams)
    title = normalize(event.title)
    if subjects >= NBA_EAST | NBA_WEST:
        return True
    if subjects == NBA_EAST:
        return "east" in title and "conference" in title
    if subjects == NBA_WEST:
        return "west" in title and "conference" in title
    return False


def basket_signals(
    events: list[Event],
    shares: int = 100,
    min_edge: float = 0.01,
    pm_rate: float = 0.05,
) -> list[Signal]:
    signals: list[Signal] = []
    for event in events:
        if not event.mutually_exclusive or not exhaustive(event):
            continue
        markets = [market for market in event.markets if market.yes_ask is not None]
        if len(markets) != len(event.markets) or len(markets) < 6:
            continue
        cost = sum(market.yes_ask or 0.0 for market in markets)
        fees = sum(
            fee_for(
                market.venue,
                market.yes_ask or 0.0,
                1.0,
                pm_rate if market.venue == "polymarket" else None,
            )
            for market in markets
        )
        edge = 1.0 - cost - fees
        if edge < min_edge or cost <= 0.05:
            continue
        legs = tuple(
            f"YES {market.subject or market.question[:24]} {_cents(market.yes_ask or 0.0)}"
            for market in markets
        )
        signals.append(
            Signal(
                kind="basket",
                label=f"{event.venue} · {event.title} · {len(markets)} outcomes",
                legs=legs,
                cost=round(cost, 4),
                fees=round(fees, 4),
                edge=round(edge, 4),
                roi=round(edge / cost, 4) if cost else 0.0,
                shares=shares,
                profit=round(edge * shares, 2),
            )
        )
    return sorted(signals, key=lambda signal: signal.edge, reverse=True)


def cross_signals(
    polymarket: list[Market],
    kalshi: list[Market],
    shares: int = 100,
    min_edge: float = 0.01,
    pm_rate: float = 0.05,
) -> list[Signal]:
    signals: list[Signal] = []
    for left, right, score in pair_markets(polymarket, kalshi):
        if left.yes_ask is None or right.no_ask is None:
            first = None
        else:
            first = (left.yes_ask, right.no_ask, left, right)
        second = None
        if right.yes_ask is not None and left.no_ask is not None:
            second = (right.yes_ask, left.no_ask, right, left)
        options = [option for option in (first, second) if option is not None]
        if not options:
            continue
        yes_price, no_price, yes_market, no_market = min(options, key=lambda item: item[0] + item[1])
        cost = yes_price + no_price
        fees = fee_for(yes_market.venue, yes_price, 1.0, pm_rate if yes_market.venue == "polymarket" else None)
        fees += fee_for(no_market.venue, no_price, 1.0, pm_rate if no_market.venue == "polymarket" else None)
        edge = 1.0 - cost - fees
        if edge < min_edge:
            continue
        subject = left.subject or right.subject or left.question[:28]
        legs = (
            f"YES {yes_market.venue} {yes_market.market_id} @ {_cents(yes_price)}",
            f"NO  {no_market.venue} {no_market.market_id} @ {_cents(no_price)}",
        )
        signals.append(
            Signal(
                kind="cross",
                label=f"{subject} · {left.kind} · {left.season} (match {score:.2f})",
                legs=legs,
                cost=round(cost, 4),
                fees=round(fees, 4),
                edge=round(edge, 4),
                roi=round(edge / cost, 4) if cost else 0.0,
                shares=shares,
                profit=round(edge * shares, 2),
            )
        )
    return sorted(signals, key=lambda signal: signal.edge, reverse=True)


def price_gaps(
    polymarket: list[Market],
    kalshi: list[Market],
    min_gap: float = 0.03,
) -> list[Gap]:
    gaps: list[Gap] = []
    for left, right, score in pair_markets(polymarket, kalshi):
        left_mid = _mid(left)
        right_mid = _mid(right)
        if left_mid is None or right_mid is None:
            continue
        gap = left_mid - right_mid
        if abs(gap) < min_gap:
            continue
        subject = left.subject or right.subject or left.question[:28]
        gaps.append(
            Gap(
                label=f"{subject} · {left.kind} · {left.season}",
                polymarket=round(left_mid, 4),
                kalshi=round(right_mid, 4),
                gap=round(gap, 4),
                detail=f"match {score:.2f}",
            )
        )
    return sorted(gaps, key=lambda item: abs(item.gap), reverse=True)


def _mid(market: Market) -> float | None:
    if market.yes_bid is not None and market.yes_ask is not None:
        return (market.yes_bid + market.yes_ask) / 2.0
    return market.yes_ask if market.yes_ask is not None else market.yes_bid
