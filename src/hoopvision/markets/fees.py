"""Taker fees, as published by each venue.

Polymarket: fee = shares * rate * p * (1 - p). Only takers pay. The rate is
0.05 for sports and 0.01 for most other categories (0 for geopolitics).
Kalshi: fee = shares * 0.07 * p * (1 - p), rounded up to the next cent per
order.

Both formulas are estimates. Check the live fee schedule before you trade.
"""

from __future__ import annotations

import math

POLYMARKET_SPORTS_RATE = 0.05
KALSHI_RATE = 0.07


def polymarket_fee(price: float, shares: float = 1.0, rate: float = POLYMARKET_SPORTS_RATE) -> float:
    if price <= 0.0 or price >= 1.0:
        return 0.0
    return round(shares * rate * price * (1.0 - price), 5)


def kalshi_fee(price: float, shares: float = 1.0) -> float:
    if price <= 0.0 or price >= 1.0:
        return 0.0
    raw = shares * KALSHI_RATE * price * (1.0 - price)
    return math.ceil(raw * 100.0 - 1e-9) / 100.0


def fee_for(venue: str, price: float, shares: float = 1.0, rate: float | None = None) -> float:
    if venue == "kalshi":
        return kalshi_fee(price, shares)
    return polymarket_fee(price, shares, POLYMARKET_SPORTS_RATE if rate is None else rate)
