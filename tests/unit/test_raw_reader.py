import pytest

from src.data.raw.raw_reader import RawVideoReader


def test_read_metadata(sample_video):
    with RawVideoReader(str(sample_video)) as reader:
        metadata = reader.read_metadata()
        assert metadata.filename == sample_video.name
        assert metadata.path == sample_video
        assert (metadata.width, metadata.height) == (64, 48)
        assert metadata.fps == pytest.approx(30.0)
        assert metadata.frame_count == 30
        assert metadata.duration_seconds == pytest.approx(1.0)


def test_read_correct_frame(sample_video):
    with RawVideoReader(str(sample_video)) as reader:
        first = reader.read_frame(0)
        later = reader.read_frame(20)
        assert first.shape == later.shape == (48, 64, 3)
        # MP4 nén mất mát nên so sánh mức sáng với sai số cho phép.
        assert first.mean() == pytest.approx(20, abs=8)
        assert later.mean() == pytest.approx(120, abs=8)


@pytest.mark.parametrize("index", [-1, 30])
def test_invalid_frame_index(sample_video, index):
    with RawVideoReader(str(sample_video)) as reader:
        with pytest.raises(IndexError):
            reader.read_frame(index)


def test_missing_video(tmp_path):
    with pytest.raises(FileNotFoundError):
        with RawVideoReader(str(tmp_path / "missing.mp4")):
            pass


def test_read_before_open(sample_video):
    reader = RawVideoReader(str(sample_video))
    with pytest.raises(RuntimeError):
        reader.read_metadata()


def test_context_manager_closes_on_error(sample_video):
    reader = RawVideoReader(str(sample_video))
    with pytest.raises(ValueError, match="test error"):
        with reader:
            assert reader.capture.isOpened()
            raise ValueError("test error")
    assert reader.capture is None
