import numpy as np
import pytest

from configs.common.tracking import ByteTrackConfig
from src.common.tracking import ByteTracker, TrackingDetection


@pytest.mark.parametrize("kwargs", [
    {"track_buffer": 0}, {"track_buffer": True}, {"match_thresh": float("nan")},
    {"track_high_thresh": 0.1}, {"fuse_score": 1},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ByteTrackConfig(**kwargs)


@pytest.mark.parametrize("bbox,score", [((2, 0, 1, 5), 1.0),
    ((0, 0, 1, 5), 1.1), ((0, 0, float("nan"), 5), 1.0)])
def test_invalid_observation(bbox, score):
    with pytest.raises(ValueError):
        TrackingDetection(bbox, score)


def test_common_mapping_and_empty_frame(monkeypatch):
    calls = []
    class Backend:
        def update(self, boxes, frame):
            calls.append(boxes.copy())
            if len(boxes):
                return np.array([[5, 6, 15, 20, 7, .75, 0, 1]], np.float32)
            return np.empty((0,), np.float32)
    monkeypatch.setattr("src.common.tracking.byte_tracker._create_backend", lambda _: Backend())
    monkeypatch.setattr("src.common.tracking.byte_tracker._make_boxes", lambda rows, shape: rows)
    tracker = ByteTracker()
    frame = np.zeros((32, 32, 3), np.uint8)
    observations = [TrackingDetection((1, 1, 4, 4), .5),
                    TrackingDetection((5, 6, 15, 20), .75)]
    match, = tracker.update(observations, frame)
    assert match.detection_index == 1 and match.object.track_id == 7
    assert match.object.confidence == pytest.approx(.75)
    np.testing.assert_allclose(calls[0], [[1,1,4,4,.5,0],[5,6,15,20,.75,0]])
    assert tracker.update([], frame) == []
    assert calls[1].shape == (0, 6)


def test_real_bytetrack_sequence_without_yolo_weights():
    pytest.importorskip("ultralytics")
    pytest.importorskip("lap")
    frame = np.zeros((64, 64, 3), np.uint8)
    tracker = ByteTracker()
    first, = tracker.update([TrackingDetection((10, 10, 30, 30), 1.0)], frame)
    second, = tracker.update([TrackingDetection((11, 10, 31, 30), 1.0)], frame)
    assert first.object.track_id == second.object.track_id
    assert tracker.update([], frame) == []
    recovered, = tracker.update([TrackingDetection((12, 10, 32, 30), 1.0)], frame)
    assert recovered.object.track_id == first.object.track_id
