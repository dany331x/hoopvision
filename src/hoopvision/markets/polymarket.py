"""Polymarket public market data (Gamma API)."""

from __future__ import annotations

import json
from typing import Any

from ..net import get_json
from .models import Event, Market

BASE = "https://gamma-api.polymarket.com"


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _outcomes(raw: dict[str, Any]) -> list[str]:
    value = raw.get("outcomes")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, list):
        return []
    return [str(item).strip().lower() for item in value]


def parse_market(raw: dict[str, Any], event: Event) -> Market | None:
    """Turn one Gamma market into a Market, or None when it is not a live binary."""
    if raw.get("closed") or raw.get("archived") or raw.get("active") is False:
        return None
    if _outcomes(raw) != ["yes", "no"]:
        return None
    if raw.get("enableOrderBook") is False:
        return None
    yes_bid = _float(raw.get("bestBid"))
    yes_ask = _float(raw.get("bestAsk"))
    if yes_bid is not None and not 0.0 < yes_bid < 1.0:
        yes_bid = None
    if yes_ask is not None and not 0.0 < yes_ask < 1.0:
        yes_ask = None
    if yes_bid is None and yes_ask is None:
        return None
    slug = str(raw.get("slug") or "")
    return Market(
        venue="polymarket",
        market_id=str(raw.get("id") or raw.get("conditionId") or slug),
        event_id=event.event_id,
        event_title=event.title,
        question=str(raw.get("question") or raw.get("groupItemTitle") or ""),
        url=f"https://polymarket.com/event/{slug}" if slug else event.url,
        yes_bid=yes_bid,
        yes_ask=yes_ask,
        # A NO share is the complement of a YES share on the same book.
        no_ask=round(1.0 - yes_bid, 4) if yes_bid is not None else None,
        no_bid=round(1.0 - yes_ask, 4) if yes_ask is not None else None,
        liquidity=_float(raw.get("liquidityNum") or raw.get("liquidity")) or 0.0,
        volume=_float(raw.get("volumeNum") or raw.get("volume")) or 0.0,
        close_time=str(raw.get("endDate") or ""),
    )


def parse_event(raw: dict[str, Any]) -> Event | None:
    slug = str(raw.get("slug") or "")
    event = Event(
        venue="polymarket",
        event_id=str(raw.get("id") or slug),
        title=str(raw.get("title") or ""),
        mutually_exclusive=bool(raw.get("negRisk")),
        url=f"https://polymarket.com/event/{slug}" if slug else "",
    )
    if raw.get("closed") or raw.get("archived"):
        return None
    for item in raw.get("markets") or []:
        market = parse_market(item, event)
        if market is not None:
            event.markets.append(market)
    return event if event.markets else None


def fetch_events(tag: str | None = "nba", limit: int = 200) -> list[Event]:
    """Read live events, newest volume first, with nested markets."""
    events: list[Event] = []
    offset = 0
    page = 50
    while len(events) < limit:
        params: dict[str, Any] = {
            "active": "true",
            "closed": "false",
            "limit": page,
            "offset": offset,
            "order": "volume24hr",
            "ascending": "false",
        }
        if tag:
            params["tag_slug"] = tag
        rows = get_json(f"{BASE}/events", params)
        if not isinstance(rows, list) or not rows:
            break
        for row in rows:
            event = parse_event(row)
            if event is not None:
                events.append(event)
        if len(rows) < page:
            break
        offset += page
    return events[:limit]
