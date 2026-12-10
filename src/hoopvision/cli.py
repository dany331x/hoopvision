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
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="analyse one frame in N; faster, and the output keeps the source duration",
    )
    parser.add_argument(
        "--batch", type=int, default=4, help="frames per detector pass (default: 4, 1 = live)"
    )
    parser.add_argument("--no-half", action="store_true", help="run the detector in FP32")
    parser.add_argument(
        "--no-compile", action="store_true", help="skip torch.compile at start-up"
    )
    parser.add_argument(
        "--preset", default="ultrafast", help="libx264 preset (default: ultrafast)"
    )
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
        try:
            calibration = CourtCalibration.from_file(args.calibration)
        except (OSError, ValueError) as error:
            print(f"error: bad calibration: {error}", file=sys.stderr)
            return 2
    config = PipelineConfig(
        confidence=args.confidence,
        max_frames=args.max_frames,
        minimap=calibration is not None and not args.no_minimap,
        stride=max(1, args.stride),
        batch=max(1, args.batch),
        half=not args.no_half,
        torch_compile=not args.no_compile,
        encoder_preset=args.preset,
    )
    pipeline = BasketballPipeline(config)
    stats = pipeline.run(source, output, calibration=calibration)
    print(f"frames   {stats.frames}")
    print(f"seconds  {stats.seconds}")
    print(f"fps      {stats.fps}")
    print(f"players  {stats.players_mean} mean")
    print(f"teams    A={stats.team_a} B={stats.team_b}")
    print(f"output   {stats.output}")
    return 0
