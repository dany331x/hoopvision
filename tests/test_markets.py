"""Tests for fees, parsing, matching, and arbitrage signals (no network)."""

from __future__ import annotations

from hoopvision.markets.fees import kalshi_fee, polymarket_fee
from hoopvision.markets.kalshi import parse_market as parse_kalshi
from hoopvision.markets.match import annotate, find_kind, find_season, pair_markets
from hoopvision.markets.models import Event, Market
from hoopvision.markets.polymarket import parse_market as parse_polymarket
from hoopvision.markets.scanner import basket_signals, cross_signals, exhaustive, price_gaps


def team_market(abbr: str, ask: float, venue: str = "polymarket") -> Market:
    return Market(
        venue=venue,
        market_id=f"{venue}-{abbr}",
        event_id="evt",
        event_title="2027 Champion",
        question=f"Will {abbr} win the 2027 title?",
        yes_bid=ask - 0.01,
        yes_ask=ask,
        subject=abbr,
        kind="champion",
        season="2027",
    )


EAST = ["ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND", "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"]


def test_fee_formulas():
    assert polymarket_fee(0.5, 100) == 1.25
    assert kalshi_fee(0.5, 1) == 0.02
    assert kalshi_fee(0.08, 1) == 0.01
    assert kalshi_fee(0.0, 100) == 0.0


def test_parse_kalshi_dollars_and_cents():
    event = Event(venue="kalshi", event_id="E", title="T")
    dollars = parse_kalshi(
        {
            "ticker": "KXNBA-27-BOS",
            "title": "Will Boston win the 2027 Pro Basketball Finals?",
            "yes_bid_dollars": "0.0800",
            "yes_ask_dollars": "0.0900",
            "no_ask_dollars": "0.9200",
            "status": "active",
        },
        event,
    )
    assert dollars is not None
    assert dollars.yes_ask == 0.09
    assert dollars.no_ask == 0.92
    cents = parse_kalshi(
        {"ticker": "X", "yes_bid": 12, "yes_ask": 14, "status": "active"}, event
    )
    assert cents is not None
    assert cents.yes_bid == 0.12
    assert cents.yes_ask == 0.14


def test_parse_polymarket_derives_no_side():
    event = Event(venue="polymarket", event_id="1", title="NBA")
    market = parse_polymarket(
        {
            "id": "42",
            "slug": "nba-2027-champion",
            "question": "Will Boston Celtics win the 2027 NBA Finals?",
            "outcomes": '["Yes", "No"]',
            "bestBid": 0.07,
            "bestAsk": 0.08,
            "active": True,
            "closed": False,
        },
        event,
    )
    assert market is not None
    assert market.no_ask == 0.93
    assert market.no_bid == 0.92
    assert market.url.endswith("nba-2027-champion")


def test_matching_uses_team_kind_and_season():
    pm = annotate(
        Market(
            venue="polymarket",
            market_id="a",
            event_id="e",
            event_title="NBA",
            question="Will Boston Celtics win the 2027 NBA Finals?",
        )
    )
    ks = annotate(
        Market(
            venue="kalshi",
            market_id="b",
            event_id="e",
            event_title="NBA",
            question="Will Boston win the 2027 Pro Basketball Finals?",
        )
    )
    assert find_kind(pm.question) == "champion"
    assert find_season(pm.question) == "2027"
    pairs = pair_markets([pm], [ks])
    assert len(pairs) == 1
    assert pairs[0][2] == 1.0
    assert pm.subject == ks.subject == "BOS"


def test_basket_finds_a_cheap_complete_event():
    markets = [team_market(abbr, 0.02) for abbr in EAST]
    event = Event(
        venue="polymarket",
        event_id="east",
        title="Eastern Conference Champion",
        markets=markets,
        mutually_exclusive=True,
    )
    assert exhaustive(event)
    signals = basket_signals([event], shares=10, min_edge=0.01)
    assert len(signals) == 1
    assert signals[0].edge > 0.5
    assert signals[0].profit > 0


def test_a_league_title_with_one_conference_is_not_exhaustive():
    markets = [team_market(abbr, 0.02) for abbr in EAST]
    event = Event(
        venue="polymarket",
        event_id="fake",
        title="NBA: 2027 Champion",
        markets=markets,
        mutually_exclusive=True,
    )
    assert not exhaustive(event)
    assert basket_signals([event], shares=100, min_edge=0.01) == []


def test_a_duplicate_team_is_not_exhaustive():
    markets = [team_market(abbr, 0.02) for abbr in EAST] + [team_market("BOS", 0.02)]
    event = Event(
        venue="polymarket",
        event_id="dup",
        title="Eastern Conference Champion",
        markets=markets,
        mutually_exclusive=True,
    )
    assert not exhaustive(event)


def test_basket_skips_a_partial_event():
    markets = [team_market(abbr, 0.02) for abbr in EAST[:8]]
    event = Event(
        venue="polymarket",
        event_id="partial",
        title="Eastern Conference Champion",
        markets=markets,
        mutually_exclusive=True,
    )
    assert not exhaustive(event)
    assert basket_signals([event], shares=10, min_edge=0.01) == []


def test_basket_rejects_an_expensive_event():
    markets = [team_market(abbr, 0.08) for abbr in EAST]
    event = Event(
        venue="kalshi",
        event_id="east",
        title="Eastern Conference Champion",
        markets=markets,
        mutually_exclusive=True,
    )
    assert basket_signals([event], shares=10, min_edge=0.01) == []


def test_cross_venue_edge_is_net_of_both_fees():
    left = annotate(
        Market(
            venue="polymarket",
            market_id="pm-bos",
            event_id="p",
            event_title="NBA",
            question="Will Boston Celtics win the 2027 NBA Finals?",
            yes_bid=0.04,
            yes_ask=0.05,
        )
    )
    right = annotate(
        Market(
            venue="kalshi",
            market_id="ks-bos",
            event_id="k",
            event_title="NBA",
            question="Will Boston win the 2027 Pro Basketball Finals?",
            yes_bid=0.08,
            yes_ask=0.09,
            no_ask=0.90,
        )
    )
    signals = cross_signals([left], [right], shares=100, min_edge=0.01)
    assert len(signals) == 1
    signal = signals[0]
    assert signal.cost == 0.95
    assert 0.0 < signal.fees < 0.02
    assert signal.edge > 0.03
    assert signal.profit == round(signal.edge * 100, 2)


def test_price_gaps_use_the_mid_price():
    left = annotate(
        Market(
            venue="polymarket",
            market_id="pm-bos",
            event_id="p",
            event_title="NBA",
            question="Will Boston Celtics win the 2027 NBA Finals?",
            yes_bid=0.14,
            yes_ask=0.16,
        )
    )
    right = annotate(
        Market(
            venue="kalshi",
            market_id="ks-bos",
            event_id="k",
            event_title="NBA",
            question="Will Boston win the 2027 Pro Basketball Finals?",
            yes_bid=0.09,
            yes_ask=0.11,
        )
    )
    gaps = price_gaps([left], [right], min_gap=0.03)
    assert len(gaps) == 1
    assert gaps[0].gap == 0.05
    assert price_gaps([left], [right], min_gap=0.06) == []
