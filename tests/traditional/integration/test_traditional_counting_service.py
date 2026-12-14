from types import SimpleNamespace

import cv2
import pytest

from configs.common.counting import CountingConfig
from src.common.counting.model import TrackedObject
from src.traditional.counting import TraditionalCountingService


def test_video_export_and_reset(tmp_path, video_factory):
    video = video_factory(frame_count=4)
    created = []
    def factory():
        state = SimpleNamespace(calls=0)
        def track(frame):
            state.calls += 1
            return [TrackedObject(1, 5, 19, 15, 29, 1.),
                    TrackedObject(2, 40, 19, 50, 29, 1.)], []
        state.track = track
        created.append(state)
        return state
    service = TraditionalCountingService(CountingConfig(20, 10, 32),
                                         tracker_factory=factory)
    output = tmp_path / "first.mp4"
    result = service.run(video, output)
    second = service.run(video, tmp_path / "second.mp4")
    assert (result.count_a, result.count_b, result.total) == (1, 1, 2)
    assert second.total == 2 and [s.calls for s in created] == [4, 4]
    assert result.frames_processed == 4
    cap = cv2.VideoCapture(str(output))
    try:
        assert cap.read()[0]
    finally:
        cap.release()
    with pytest.raises(FileExistsError):
        service.run(video, output)


def test_invalid_zone(tmp_path, video_factory):
    video = video_factory(frame_count=2)
    service = TraditionalCountingService(CountingConfig(1000, 10, 32))
    with pytest.raises(ValueError, match="Invalid counting zone"):
        service.run(video, tmp_path / "bad.mp4")
