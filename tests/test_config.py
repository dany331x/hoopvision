import pytest

from hoopvision.config import PipelineConfig


def test_defaults_are_valid():
    config = PipelineConfig().validated()
    assert config.confidence == 0.35


@pytest.mark.parametrize("confidence", [0.0, 1.0, -0.2, 1.4])
def test_bad_confidence(confidence):
    with pytest.raises(ValueError):
        PipelineConfig(confidence=confidence).validated()


def test_bad_max_frames():
    with pytest.raises(ValueError):
        PipelineConfig(max_frames=0).validated()


def test_bad_stride_and_batch():
    with pytest.raises(ValueError):
        PipelineConfig(stride=0).validated()
    with pytest.raises(ValueError):
        PipelineConfig(batch=0).validated()


def test_minimap_floor_size():
    with pytest.raises(ValueError):
        PipelineConfig(minimap_width=100).validated()
