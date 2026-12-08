from pathlib import Path

import pytest

from configs.extraction import ExtractionConfig
from src.data.raw.model import VideoMetadata
from src.data.extraction.frame_sampler import FrameSampler


def make_metadata(fps=60.0, frame_count=577):
    """Không cần video thật vì sampler chỉ xử lý metadata."""
    return VideoMetadata(
        filename="lemon_01.mp4", path=Path("lemon_01.mp4"),
        width=1080, height=1920, fps=fps, frame_count=frame_count
    )


def test_uniform_sampling():
    sampler = FrameSampler(ExtractionConfig(sampling_fps=3.0))
    indices = sampler.sample(make_metadata())
    assert indices == list(range(0, 577, 20))
    assert len(indices) == 29


def test_fractional_interval():
    sampler = FrameSampler(ExtractionConfig(sampling_fps=4.0))
    indices = sampler.sample(make_metadata(fps=30.0, frame_count=30))
    # Python round() làm tròn 22.5 thành 22; frame 30 nằm ngoài video.
    assert indices == [0, 8, 15, 22]


def test_sampling_at_source_fps():
    sampler = FrameSampler(ExtractionConfig(sampling_fps=30.0))
    assert sampler.sample(make_metadata(fps=30.0, frame_count=5)) == list(range(5))


@pytest.mark.parametrize("fps, frame_count", [(0, 30), (-1, 30), (float("nan"), 30), (30, 0)])
def test_invalid_metadata(fps, frame_count):
    sampler = FrameSampler(ExtractionConfig())
    with pytest.raises(ValueError):
        sampler.sample(make_metadata(fps=fps, frame_count=frame_count))


@pytest.mark.parametrize("sampling_fps", [0, -1, 61, float("inf")])
def test_invalid_sampling_fps(sampling_fps):
    with pytest.raises(ValueError):
        sampler = FrameSampler(ExtractionConfig(sampling_fps=sampling_fps))
        sampler.sample(make_metadata())
