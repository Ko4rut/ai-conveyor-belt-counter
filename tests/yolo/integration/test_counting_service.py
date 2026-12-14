from types import SimpleNamespace

from ultralytics.engine.results import Results
from src.common.counting.model import TrackedObject
from src.common.tracking import TrackMatch

import cv2
import pytest
import torch

from configs.common.counting import CountingConfig
from src.yolo.counting.service import CountingService


class FakeModel:
    """Thay YOLO bằng các track đã biết, không cần tải weights hay GPU."""

    def __init__(self):
        self.calls = 0

    def predict(self, **kwargs):
        self.calls += 1
        return [Results(kwargs["source"], "synthetic", {0: "lemon"},
                        boxes=torch.tensor([[5.,19.,15.,29.,.9,0.],
                                            [40.,19.,50.,29.,.8,0.]]))]


@pytest.fixture
def prepared(tmp_path, video_factory, monkeypatch):
    video = video_factory(frame_count=4)
    weights = tmp_path / "fake.pt"
    weights.touch()
    models = []

    def load(_):
        model = FakeModel()
        models.append(model)
        return model

    monkeypatch.setattr("src.yolo.counting.service.ModelLoader.load", load)
    def make_tracker(config):
        def update(detections, frame):
            return [TrackMatch(TrackedObject(i+1, *d.bbox, d.confidence), i, d.class_id)
                    for i, d in enumerate(detections)]
        return SimpleNamespace(update=update)
    monkeypatch.setattr("src.yolo.counting.tracker.ByteTracker", make_tracker)
    config = CountingConfig(line_y=20, trigger_buffer=10, belt_divider=32)
    return CountingService(config, weights), video, models


def test_export_and_count(prepared, tmp_path):
    service, video, models = prepared
    output = tmp_path / "result.mp4"
    result = service.run(video, output)
    assert (result.count_a, result.count_b, result.total) == (1, 1, 2)
    assert result.frames_processed == models[0].calls == 4
    assert result.source_fps == pytest.approx(30)
    assert result.processing_fps > 0
    assert not result.stopped_early
    assert result.output_path == output
    cap = cv2.VideoCapture(str(output))
    try:
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (48, 64, 3)
            count += 1
        assert count == 4
    finally:
        cap.release()


def test_run_does_not_reuse_tracks(prepared, tmp_path):
    service, video, models = prepared
    first = service.run(video, tmp_path / "first.mp4")
    second = service.run(video, tmp_path / "second.mp4")
    assert first.total == second.total == 2
    assert len(models) == 2
    assert [model.calls for model in models] == [4, 4]


def test_existing_output_not_overwritten(prepared, tmp_path):
    service, video, models = prepared
    output = tmp_path / "result.mp4"
    output.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        service.run(video, output)
    assert output.read_bytes() == b"existing"
    assert not models


def test_source_is_not_overwritten(prepared):
    service, video, models = prepared
    original = video.read_bytes()
    with pytest.raises(ValueError, match="Output must differ"):
        service.run(video, video)
    assert video.read_bytes() == original
    assert not models


def test_invalid_zone_rejected(prepared, tmp_path):
    service, video, models = prepared
    service.config.line_y = 1000
    output = tmp_path / "result.mp4"
    with pytest.raises(ValueError, match="Invalid counting zone"):
        service.run(video, output)
    assert not output.exists()
    assert not models


def test_missing_weights(prepared, tmp_path):
    service, video, models = prepared
    service.weights.unlink()
    with pytest.raises(FileNotFoundError):
        service.run(video, tmp_path / "result.mp4")
    assert not models


def test_failed_inference_does_not_publish_output(prepared, tmp_path, monkeypatch):
    service, video, _ = prepared

    def fail(self, **kwargs):
        raise RuntimeError("fake inference failure")

    monkeypatch.setattr(FakeModel, "predict", fail)
    output = tmp_path / "result.mp4"
    with pytest.raises(RuntimeError, match="fake inference failure"):
        service.run(video, output)
    assert not output.exists()
    assert not list(tmp_path.glob(".counting-*"))
