from types import SimpleNamespace

import cv2
import pytest

from configs.common.counting import CountingConfig
from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.common.counting.model import TrackedObject
from src.traditional.counting import TraditionalCountingService
from src.traditional.counting import service as counting_service
from src.traditional.instance_separation.marker_suppressor import MarkerSuppressor
from src.traditional.instance_separation.component_h_maxima import ComponentHMaximaMarkerExtractor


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


def mock_preview(monkeypatch):
    shown = []
    monkeypatch.setattr(cv2, "namedWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "resizeWindow", lambda *args: None)
    monkeypatch.setattr(cv2, "imshow", lambda name, frame: shown.append(frame.copy()))
    monkeypatch.setattr(cv2, "waitKey", lambda delay: ord("q"))
    monkeypatch.setattr(cv2, "getWindowProperty", lambda *args: 1)
    monkeypatch.setattr(cv2, "destroyWindow", lambda *args: None)
    return shown


def test_preview_only_no_writer_and_quit(tmp_path, video_factory, monkeypatch):
    video = video_factory(frame_count=4)
    shown = mock_preview(monkeypatch)
    monkeypatch.setattr(cv2, "VideoWriter", lambda *args: pytest.fail("unexpected writer"))
    tracker = SimpleNamespace(track=lambda frame: ([], []))
    service = TraditionalCountingService(CountingConfig(20, 10, 32),
                                         tracker_factory=lambda: tracker)
    result = service.run(video, show=True, show_boxes=False, show_ids=False)
    assert result.output_path is None and result.stopped_early
    assert result.frames_processed == len(shown) == 1


def test_camera_preview_with_mask_uses_one_detailed_call(monkeypatch):
    import numpy as np
    frame = np.zeros((48, 64, 3), np.uint8)
    labels = np.ones((48, 64), np.int32)
    released, calls = [], []

    class Camera:
        def isOpened(self): return True
        def read(self): return True, frame.copy()
        def get(self, prop): return 0.0
        def release(self): released.append(True)

    monkeypatch.setattr(cv2, "VideoCapture", lambda source: Camera())
    shown = mock_preview(monkeypatch)
    def track_frame(image):
        calls.append(image)
        return SimpleNamespace(objects=[], instance_labels=labels, centroids={})
    tracker = SimpleNamespace(track_frame=track_frame)
    service = TraditionalCountingService(CountingConfig(20, 10, 32),
                                         tracker_factory=lambda: tracker)
    result = service.run(0, show=True, show_masks=True, show_boxes=False, show_ids=False)
    assert result.video_path == 0 and result.source_fps == 30.
    assert result.stopped_early and result.output_path is None
    assert len(calls) == len(shown) == len(released) == 1


def test_requires_output_or_preview(video_factory):
    with pytest.raises(ValueError, match="preview"):
        TraditionalCountingService(CountingConfig(20, 10, 32)).run(video_factory())


@pytest.mark.parametrize("height,backend,extractor_type", [
    (None, "full-frame", None),
    (2.5, "full-frame", MarkerSuppressor),
    (5.0, "component-crop", ComponentHMaximaMarkerExtractor),
])
def test_video_pipeline_selects_marker_extractor(tmp_path, video_factory, monkeypatch,
                                                 height, backend, extractor_type):
    video = video_factory(frame_count=2)
    separators = []

    def tracker(config, *, separator=None):
        separators.append(separator)
        return SimpleNamespace(track=lambda frame: ([], []))

    monkeypatch.setattr(counting_service, "TraditionalTracker", tracker)
    marker_config = (MarkerSuppressionConfig(h_maxima_height=height)
                     if height is not None else None)
    service = TraditionalCountingService(CountingConfig(20, 10, 32),
                                         marker_suppression_config=marker_config,
                                         h_maxima_backend=backend)
    result = service.run(video, tmp_path / "selected.mp4")
    assert result.frames_processed == 2
    if height is None:
        assert separators == [None]
    else:
        assert isinstance(separators[0].marker_extractor, extractor_type)
        assert separators[0].marker_extractor.config == marker_config


def test_component_backend_requires_config():
    with pytest.raises(ValueError, match="requires marker_suppression_config"):
        TraditionalCountingService(CountingConfig(20, 10, 32),
                                   h_maxima_backend="component-crop")
