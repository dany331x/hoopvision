"""Tests for the batch runner's loop, failure isolation, and calibration pass-through."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest

from hoopvision import batch


class FakePipeline:
    """Stands in for the detector so the batch loop runs without model weights."""

    seen: ClassVar[list] = []

    def __init__(self, config) -> None:
        self.config = config

    def run(self, source, output, calibration=None):
        FakePipeline.seen.append(calibration)
        if "bad" in Path(source).name:
            raise RuntimeError("cannot open video")
        return SimpleNamespace(
            frames=10,
            seconds=1.0,
            fps=10.0,
            players=5,
            players_mean=4.5,
            team_a=2,
            team_b=3,
            output=str(output),
        )


@pytest.fixture
def fake_pipeline(monkeypatch):
    FakePipeline.seen = []
    monkeypatch.setattr(batch, "BasketballPipeline", FakePipeline)


def make_clips(folder: Path, *names: str) -> Path:
    folder.mkdir()
    for name in names:
        (folder / name).write_bytes(b"not a video")
    return folder


def test_batch_keeps_going_after_one_bad_clip(tmp_path, fake_pipeline):
    clips = make_clips(tmp_path / "clips", "bad.mp4", "good.mp4")
    code = batch.main([str(clips), "-o", str(tmp_path / "out")])
    rows = json.loads((tmp_path / "out" / "report.json").read_text(encoding="utf-8"))
    assert code == 1
    assert [row["clip"] for row in rows] == ["bad.mp4", "good.mp4"]
    assert "cannot open video" in rows[0]["error"]
    assert rows[1]["frames"] == 10


def test_batch_passes_a_calibration_to_every_clip(tmp_path, fake_pipeline):
    clips = make_clips(tmp_path / "clips", "one.mp4")
    calibration = tmp_path / "court.json"
    calibration.write_text(
        json.dumps(
            {
                "image_points": [[0, 0], [100, 0], [100, 100], [0, 100]],
                "court_points": [[0, 0], [28, 0], [28, 15], [0, 15]],
            }
        ),
        encoding="utf-8",
    )
    code = batch.main(
        [str(clips), "-o", str(tmp_path / "out"), "-c", str(calibration)]
    )
    assert code == 0
    assert FakePipeline.seen[0] is not None
    assert FakePipeline.seen[0].name == "court"


def test_batch_reports_a_missing_folder(tmp_path, capsys):
    assert batch.main([str(tmp_path / "missing")]) == 2
    assert "folder not found" in capsys.readouterr().err
