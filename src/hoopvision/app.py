"""Gradio demo for HoopVision."""

from __future__ import annotations

import time
from pathlib import Path

import gradio as gr

from .config import PipelineConfig
from .court import CourtCalibration
from .pipeline import BasketballPipeline
from .video import probe_fps

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = ROOT / "data" / "sample_canberra.mp4"
SAMPLE_CALIBRATION = ROOT / "data" / "sample_calibration.json"
RUNS = ROOT / "runs"
PROGRESS = gr.Progress()


def analyze(
    video_path: str | None,
    confidence: float,
    seconds: float,
    progress: gr.Progress = PROGRESS,
) -> tuple[str | None, str]:
    source = Path(video_path) if video_path else SAMPLE_VIDEO
    if not source.is_file():
        return None, f"Sample clip is missing at `{source}`."
    bundle = source.resolve() == SAMPLE_VIDEO.resolve()
    calibration = CourtCalibration.from_file(SAMPLE_CALIBRATION) if bundle else None
    config = PipelineConfig(
        confidence=float(confidence),
        minimap=calibration is not None,
        max_frames=max(1, round(seconds * probe_fps(source))),
    )
    RUNS.mkdir(parents=True, exist_ok=True)
    target = RUNS / f"demo_{int(time.time())}.mp4"
    try:
        stats = BasketballPipeline(config).run(
            source, target, calibration=calibration, progress=progress
        )
    except Exception as error:  # noqa: BLE001 - show the message in the UI
        return None, f"Analysis failed: {error}"
    scope = "with the bundled court calibration" if calibration else "without a court calibration"
    where = "on court" if calibration else "in frame"
    report = (
        f"**{stats.frames} frames** in **{stats.seconds:.1f}s** "
        f"({stats.fps:.1f} fps) {scope}.\n\n"
        f"Players {where} at the last frame: **{stats.players}**. "
        f"Team A samples: {stats.team_a} · Team B samples: {stats.team_b}."
    )
    return str(target), report


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="HoopVision") as demo:
        gr.Markdown(
            "# HoopVision\n"
            "Basketball video → player tracking → tactical map. "
            "The bundled clip runs with a floor calibration; uploads run tracking only."
        )
        with gr.Row():
            with gr.Column(scale=3):
                video = gr.Video(label="Basketball clip (leave empty for the sample)", format="mp4")
                confidence = gr.Slider(0.1, 0.9, value=0.35, step=0.05, label="Detector threshold")
                seconds = gr.Slider(2, 17, value=8, step=1, label="Seconds to process")
                run = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=2):
                result = gr.Video(label="Result")
                report = gr.Markdown()
        run.click(analyze, [video, confidence, seconds], [result, report])
        gr.Examples(examples=[[str(SAMPLE_VIDEO), 0.35, 8]], inputs=[video, confidence, seconds])
        gr.Markdown(
            "Detector: RF-DETR Nano (COCO, Apache 2.0). Tracker: ByteTrack via Supervision. "
            "Team colours come from a two-cluster jersey model, not from labels."
        )
    return demo


def main() -> None:
    build_demo().queue().launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
