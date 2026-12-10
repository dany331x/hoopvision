"""Run the tracking pipeline over many clips and report per-clip numbers."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import PipelineConfig
from .court import CourtCalibration
from .pipeline import BasketballPipeline
from .video import probe_size


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hoopvision-batch",
        description="Run the tracking pipeline over every clip in a folder.",
    )
    parser.add_argument("folder", help="folder that holds the clips")
    parser.add_argument(
        "-o",
        "--output",
        default="runs/batch",
        help="output folder for the annotated clips and report.json (default: runs/batch)",
    )
    parser.add_argument("--pattern", default="*.mp4", help="glob for clip files (default: *.mp4)")
    parser.add_argument(
        "-c",
        "--calibration",
        help="court calibration JSON for clips from one fixed camera; adds the map",
    )
    parser.add_argument("--max-frames", type=int, default=300, help="frames per clip (default: 300)")
    parser.add_argument("--confidence", type=float, default=0.35, help="detector threshold")
    parser.add_argument(
        "--stride",
        type=int,
        default=1,
        help="analyse one frame in N (default: 1)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    folder = Path(args.folder)
    if not folder.is_dir():
        print(f"error: folder not found: {folder}", file=sys.stderr)
        return 2
    clips = sorted(path for path in folder.glob(args.pattern) if path.is_file())
    if not clips:
        print(f"error: no clips match {args.pattern} in {folder}", file=sys.stderr)
        return 2

    calibration = None
    if args.calibration:
        try:
            calibration = CourtCalibration.from_file(args.calibration)
        except (OSError, ValueError) as error:
            print(f"error: bad calibration: {error}", file=sys.stderr)
            return 2

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = BasketballPipeline(
        PipelineConfig(
            confidence=args.confidence,
            max_frames=args.max_frames,
            minimap=calibration is not None,
            stride=max(1, args.stride),
        )
    )

    rows: list[dict[str, Any]] = []
    for number, clip in enumerate(clips, 1):
        row: dict[str, Any] = {"clip": clip.name}
        try:
            width, height = probe_size(clip)
            row.update(width=width, height=height)
            stats = pipeline.run(
                clip, out_dir / f"{clip.stem}_tracked.mp4", calibration=calibration
            )
        except Exception as error:  # noqa: BLE001 - one bad clip must not stop the batch
            row["error"] = f"{type(error).__name__}: {error}"
            print(f"[{number}/{len(clips)}] {clip.name}: FAILED {row['error']}")
        else:
            row.update(
                frames=stats.frames,
                seconds=stats.seconds,
                fps=stats.fps,
                players=stats.players,
                players_mean=stats.players_mean,
                team_a=stats.team_a,
                team_b=stats.team_b,
            )
            print(
                f"[{number}/{len(clips)}] {clip.name}: {stats.frames} frames at "
                f"{width}x{height}, {stats.fps:.1f} fps, mean players "
                f"{stats.players_mean:.1f}"
            )
        rows.append(row)

    report = out_dir / "report.json"
    report.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    done = [row for row in rows if "error" not in row]
    print()
    print(f"clips    {len(rows)} ({len(done)} ok, {len(rows) - len(done)} failed)")
    if done:
        frames = sum(int(row["frames"]) for row in done)
        seconds = sum(float(row["seconds"]) for row in done)
        label = "clip" if len(done) == 1 else "clips"
        print(f"speed    {frames / seconds:.1f} fps mean over {len(done)} {label}")
    print(f"report   {report}")
    return 0 if len(done) == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
