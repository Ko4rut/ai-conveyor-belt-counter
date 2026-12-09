from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from src.common.video import RawVideoReader


def test_iter_frames_reads_all_frames_in_order(sample_video):
    with RawVideoReader(sample_video) as reader:
        count = 0
        for index, frame in enumerate(reader.iter_frames()):
            assert frame.shape == (48, 64, 3)
            assert frame.dtype == np.uint8
            assert frame.mean() == pytest.approx(index * 5 + 20, abs=8)
            count += 1
        assert count == 30
        assert next(reader.iter_frames(), None) is None


def test_iter_frames_starts_after_indexed_read(sample_video):
    with RawVideoReader(sample_video) as reader:
        reader.read_frame(10)
        iterator = reader.iter_frames()
        frame = next(iterator)
        assert frame.mean() == pytest.approx(75, abs=8)
        assert sum(1 for _ in iterator) == 18


def test_iter_frames_is_lazy_and_does_not_seek(tmp_path):
    first = np.zeros((2, 3, 3), dtype=np.uint8)
    second = np.ones((2, 3, 3), dtype=np.uint8)
    capture = Mock()
    capture.isOpened.return_value = True
    capture.read.side_effect = [(True, first), (True, second), (False, None)]
    reader = RawVideoReader(tmp_path / "unused.mp4")
    reader.capture = capture

    iterator = reader.iter_frames()
    capture.read.assert_not_called()
    assert next(iterator) is first
    assert capture.read.call_count == 1
    assert next(iterator) is second
    assert capture.read.call_count == 2
    with pytest.raises(StopIteration):
        next(iterator)
    assert capture.read.call_count == 3
    capture.set.assert_not_called()


def test_iter_frames_before_open(sample_video):
    reader = RawVideoReader(sample_video)
    with pytest.raises(RuntimeError, match="Video is not opened"):
        next(reader.iter_frames())


def test_iter_frames_releases_capture_on_early_exit(sample_video):
    reader = RawVideoReader(sample_video)
    with reader:
        capture = reader.capture
        for frame in reader.iter_frames():
            assert frame is not None
            break
        assert capture.isOpened()
    assert reader.capture is None
    assert not capture.isOpened()


@pytest.mark.parametrize("reopen", [False, True])
def test_iter_frames_rejects_closed_or_reopened_capture(sample_video, reopen):
    with RawVideoReader(sample_video) as reader:
        iterator = reader.iter_frames()
        next(iterator)
        reader.close()
        if reopen:
            reader.open()
        with pytest.raises(RuntimeError, match="closed or reopened"):
            next(iterator)


def test_reopen_starts_from_first_frame(sample_video):
    with RawVideoReader(sample_video) as reader:
        reader.read_frame(20)
        reader.open()
        assert reader.capture.get(cv2.CAP_PROP_POS_FRAMES) == 0
        frame = next(reader.iter_frames())
        assert frame.mean() == pytest.approx(20, abs=8)
