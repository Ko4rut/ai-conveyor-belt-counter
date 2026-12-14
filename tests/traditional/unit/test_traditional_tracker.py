from types import SimpleNamespace

import numpy as np

from src.common.counting.model import TrackedObject
from src.common.tracking import TrackMatch
from src.traditional.counting.adapter import to_tracking_detections
from src.traditional.counting.tracker import TraditionalTracker
from src.traditional.object_detection import Detection


def test_adapter_has_fixed_score_and_preserves_xyxy():
    detection = Detection(71, (1, 2, 7, 9), (4., 5.), 12)
    observation, = to_tracking_detections([detection])
    assert observation.bbox == (1., 2., 7., 9.)
    assert observation.confidence == 1.0 and observation.class_id == 0
    assert to_tracking_detections([]) == []


def test_traditional_tracker_composes_stages_and_forwards_empty_frames():
    detections = [Detection(11, (1, 2, 7, 9), (4., 5.), 12)]
    calls = []
    frame = np.zeros((12, 12, 3), np.uint8)
    def update(observations, image):
        assert image is frame
        calls.append(observations)
        return [TrackMatch(TrackedObject(99, 1, 2, 7, 9, 1.0), 0, 0)] if observations else []
    tracker = TraditionalTracker(
        foreground=SimpleNamespace(process=lambda image: image[:, :, 0]),
        separator=SimpleNamespace(process=lambda mask: mask.astype(np.int32)),
        detector=SimpleNamespace(process=lambda labels: detections.copy()),
        tracker=SimpleNamespace(update=update),
    )
    objects, found = tracker.track(frame)
    assert found == detections and objects[0].track_id == 99
    detections.clear()
    assert tracker.track(frame) == ([], [])
    assert calls[1] == []
