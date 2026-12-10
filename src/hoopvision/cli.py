"""Command line interface."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PipelineConfig
from .court import CourtCalibration
from .pipeline import BasketballPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoopvision",
        description="Detect and track basketball players, then draw a tactical map.",
    )
    parser.add_argument("video", help="input video file")
    parser.add_argument(
        "-o",
        "--output",
        help="output MP4 path (default: runs/<name>_hoopvision.mp4)",
    )
    parser.add_argument(
        "-c",
        "--calibration",
        help="floor calibration JSON used for the minimap",
    )
    parser.add_argument("--confidence", type=float, default=0.35, help="detector threshold")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    parser.add_argument("--no-minimap", action="store_true", help="disable the minimap")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = Path(args.video)
    if not source.is_file():
        print(f"error: input not found: {source}", file=sys.stderr)
        return 2
    output = Path(args.output) if args.output else Path("runs") / f"{source.stem}_hoopvision.mp4"
    calibration = None
    if args.calibration:
        calibration = CourtCalibration.from_file(args.calibration)
    config = PipelineConfig(
        confidence=args.confidence,
        max_frames=args.max_frames,
        minimap=calibration is not None and not args.no_minimap,
    )
    pipeline = BasketballPipeline(config)
    stats = pipeline.run(source, output, calibration=calibration)
    print(f"frames   {stats.frames}")
    print(f"seconds  {stats.seconds}")
    print(f"fps      {stats.fps}")
    print(f"teams    A={stats.team_a} B={stats.team_b}")
    print(f"output   {stats.output}")
    return 0
