"""Market and event records shared by both venues."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Market:
    venue: str
    market_id: str
    event_id: str
    event_title: str
    question: str
    url: str = ""
    yes_bid: float | None = None
    yes_ask: float | None = None
    no_bid: float | None = None
    no_ask: float | None = None
    liquidity: float = 0.0
    volume: float = 0.0
    close_time: str = ""
    subject: str = ""
    kind: str = ""
    season: str = ""



@dataclass(slots=True)
class Event:
    venue: str
    event_id: str
    title: str
    markets: list[Market] = field(default_factory=list)
    mutually_exclusive: bool = False
    url: str = ""
