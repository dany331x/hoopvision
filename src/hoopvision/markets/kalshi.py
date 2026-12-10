"""Kalshi public market data (trade-api v2)."""

from __future__ import annotations

from typing import Any

from .http import get_json
from .models import Event, Market

BASE = "https://api.elections.kalshi.com/trade-api/v2"


def _price(raw: dict[str, Any], key: str) -> float | None:
    """Read a price in dollars, falling back to the older cents field."""
    dollars = raw.get(f"{key}_dollars")
    if dollars not in (None, ""):
        try:
            value = float(dollars)
            return value if 0.0 < value < 1.0 else None
        except (TypeError, ValueError):
            return None
    cents = raw.get(key)
    if cents in (None, ""):
        return None
    try:
        value = float(cents) / 100.0
    except (TypeError, ValueError):
        return None
    return value if 0.0 < value < 1.0 else None


def _money(raw: dict[str, Any], key: str) -> float:
    for name in (f"{key}_dollars", key):
        value = raw.get(name)
        if value not in (None, ""):
            try:
                return float(value)
            except (TypeError, ValueError):
                return 0.0
    return 0.0


def parse_market(raw: dict[str, Any], event: Event) -> Market | None:
    if raw.get("status") not in (None, "active", "open"):
        return None
    if raw.get("market_type") not in (None, "binary"):
        return None
    yes_bid = _price(raw, "yes_bid")
    yes_ask = _price(raw, "yes_ask")
    no_bid = _price(raw, "no_bid")
    no_ask = _price(raw, "no_ask")
    if yes_ask is None and no_ask is None:
        return None
    ticker = str(raw.get("ticker") or "")
    return Market(
        venue="kalshi",
        market_id=ticker,
        event_id=event.event_id,
        event_title=event.title,
        question=str(raw.get("title") or raw.get("yes_sub_title") or ticker),
        url="",
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        no_bid=no_bid,
        no_ask=no_ask,
        liquidity=_money(raw, "liquidity"),
        volume=_money(raw, "volume_24h"),
        close_time=str(raw.get("close_time") or ""),
    )


def parse_event(raw: dict[str, Any]) -> Event | None:
    event = Event(
        venue="kalshi",
        event_id=str(raw.get("event_ticker") or ""),
        title=str(raw.get("title") or ""),
        mutually_exclusive=bool(raw.get("mutually_exclusive")),
    )
    for item in raw.get("markets") or []:
        market = parse_market(item, event)
        if market is not None:
            event.markets.append(market)
    return event if event.markets else None


def fetch_events(series: str | None = "KXNBA", limit: int = 200) -> list[Event]:
    """Read open events with nested markets, following the cursor."""
    events: list[Event] = []
    cursor = ""
    page = 100
    while len(events) < limit:
        params: dict[str, Any] = {
            "status": "open",
            "limit": page,
            "with_nested_markets": "true",
        }
        if series:
            params["series_ticker"] = series
        if cursor:
            params["cursor"] = cursor
        payload = get_json(f"{BASE}/events", params)
        if not isinstance(payload, dict):
            break
        rows = payload.get("events") or []
        for row in rows:
            event = parse_event(row)
            if event is not None:
                events.append(event)
        cursor = str(payload.get("cursor") or "")
        if not cursor or len(rows) < page:
            break
    return events[:limit]
