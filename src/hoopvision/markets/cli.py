"""hoopvision-markets: scan Polymarket and Kalshi for price inconsistencies."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from . import kalshi, polymarket
from .http import FetchError
from .match import annotate_all
from .models import Event
from .scanner import Signal, basket_signals, cross_signals, price_gaps

DISCLAIMER = (
    "Quotes are top of book only. Fees are modeled: Polymarket 5% of p(1-p) on sports, "
    "Kalshi 7% of p(1-p) rounded up. Depth, slippage, and execution risk can remove "
    "any edge. This is a research tool, not financial advice."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoopvision-markets",
        description="Find price inconsistencies between Polymarket and Kalshi.",
    )
    parser.add_argument("--tag", default="nba", help="Polymarket tag slug (default: nba)")
    parser.add_argument("--series", default="KXNBA", help="Kalshi series ticker (default: KXNBA)")
    parser.add_argument("--all", action="store_true", help="scan every open market, not just NBA")
    parser.add_argument("--limit", type=int, default=200, help="events per venue (default: 200)")
    parser.add_argument(
        "--min-edge", type=float, default=0.01, help="minimum net edge per $1 (default: 0.01)"
    )
    parser.add_argument(
        "--gap", type=float, default=0.03, help="minimum price gap to list (default: 0.03)"
    )
    parser.add_argument("--size", type=int, default=100, help="shares per basket (default: 100)")
    parser.add_argument(
        "--pm-fee", type=float, default=0.05, help="Polymarket taker rate (default: 0.05)"
    )
    parser.add_argument("--json", help="write the full result to this JSON file")
    parser.add_argument("--watch", type=float, default=0.0, help="rescan every N seconds")
    parser.add_argument("--no-polymarket", action="store_true", help="skip Polymarket")
    parser.add_argument("--no-kalshi", action="store_true", help="skip Kalshi")
    return parser


def _load(args: argparse.Namespace) -> tuple[list[Event], list[Event]]:
    pm_events: list[Event] = []
    ks_events: list[Event] = []
    if not args.no_polymarket:
        tag = None if args.all else args.tag
        pm_events = polymarket.fetch_events(tag=tag, limit=args.limit)
        for event in pm_events:
            event.markets = annotate_all(event.markets)
    if not args.no_kalshi:
        series = None if args.all else args.series
        ks_events = kalshi.fetch_events(series=series, limit=args.limit)
        for event in ks_events:
            event.markets = annotate_all(event.markets)
    return pm_events, ks_events


def _flatten(events: list[Event]) -> list:
    return [market for event in events for market in event.markets]


def _print_signal(signal: Signal) -> None:
    print(
        f"  {signal.kind:<6} edge {signal.edge * 100:+.2f}c/$1   "
        f"roi {signal.roi * 100:+.1f}%   cost ${signal.capital:.2f}   "
        f"profit ${signal.profit:+.2f}"
    )
    print(f"    {signal.label}")
    for leg in signal.legs[:6]:
        print(f"      {leg}")
    if len(signal.legs) > 6:
        print(f"      ... {len(signal.legs) - 6} more legs")


def scan_once(args: argparse.Namespace) -> dict:
    pm_events, ks_events = _load(args)
    pm_markets = _flatten(pm_events)
    ks_markets = _flatten(ks_events)
    all_baskets = basket_signals(
        pm_events + ks_events, shares=args.size, min_edge=-1.0, pm_rate=args.pm_fee
    )
    all_crosses = cross_signals(
        pm_markets, ks_markets, shares=args.size, min_edge=-1.0, pm_rate=args.pm_fee
    )
    baskets = [item for item in all_baskets if item.edge >= args.min_edge]
    crosses = [item for item in all_crosses if item.edge >= args.min_edge]
    ranked = sorted(all_baskets + all_crosses, key=lambda item: item.edge, reverse=True)
    near = [item for item in ranked if 0.0 < item.edge < args.min_edge][:3]
    closest = [item for item in ranked if item.edge <= 0.0][:3]
    gaps = price_gaps(pm_markets, ks_markets, min_gap=args.gap)

    print(f"polymarket  {len(pm_markets)} markets in {len(pm_events)} events")
    print(f"kalshi      {len(ks_markets)} markets in {len(ks_events)} events")
    print(f"baskets     {len(baskets)} at or above {args.min_edge * 100:.1f}c net edge")
    print(f"cross       {len(crosses)} at or above {args.min_edge * 100:.1f}c net edge")
    print(f"gaps        {len(gaps)} at or above {args.gap * 100:.1f}c")
    for signal in sorted(baskets + crosses, key=lambda item: item.edge, reverse=True):
        _print_signal(signal)
    if near:
        print()
        print(f"near misses (positive, below {args.min_edge * 100:.1f}c, not a trade)")
        for signal in near:
            _print_signal(signal)
    elif not baskets and not crosses and closest:
        print()
        print("closest to break even (negative after fees, not a trade)")
        for signal in closest:
            _print_signal(signal)
    if gaps:
        print()
        print("price gaps (not arbitrage: the two venues disagree)")
        for item in gaps[:10]:
            side = "Polymarket higher" if item.gap > 0 else "Kalshi higher"
            print(
                f"  {item.label:<38} pm {item.polymarket * 100:5.1f}c  "
                f"ks {item.kalshi * 100:5.1f}c  gap {abs(item.gap) * 100:4.1f}c  {side}"
            )
    print()
    print(DISCLAIMER)

    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "polymarket": {"markets": len(pm_markets), "events": len(pm_events)},
        "kalshi": {"markets": len(ks_markets), "events": len(ks_events)},
        "signals": [asdict(item) for item in baskets + crosses],
        "near": [asdict(item) for item in near],
        "closest": [asdict(item) for item in closest],
        "gaps": [asdict(item) for item in gaps],
        "min_edge": args.min_edge,
        "size": args.size,
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    while True:
        started = time.strftime("%H:%M:%S")
        print(f"=== scan {started} ===")
        try:
            result = scan_once(args)
        except FetchError as error:
            print(f"error: {error}", file=sys.stderr)
            return 1
        if args.json:
            path = Path(args.json)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(f"json        {path}")
        if args.watch <= 0:
            return 0
        time.sleep(max(5.0, args.watch))


if __name__ == "__main__":
    raise SystemExit(main())
