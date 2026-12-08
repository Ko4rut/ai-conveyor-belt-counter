from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.yolo.counting.tracker import ObjectTracker


@pytest.mark.parametrize("boxes", [None, SimpleNamespace(id=None)])
def test_no_tracking_ids(boxes):
    tracker = ObjectTracker(model=None)
    assert tracker.extract_objects(SimpleNamespace(boxes=boxes)) == []


def test_extract_tracking_objects():
    tracker = ObjectTracker(model=None)
    boxes = SimpleNamespace(
        id=torch.tensor([7., 9.]),
        xyxy=torch.tensor([[10., 20., 30., 40.], [1., 2., 3., 4.]]),
        conf=torch.tensor([0.95, 0.8])
    )
    objects = tracker.extract_objects(SimpleNamespace(boxes=boxes))
    assert [obj.track_id for obj in objects] == [7, 9]
    assert objects[0].center_x == 20
    assert objects[0].center_y == 30
    assert objects[0].confidence == pytest.approx(0.95)


def test_track_passes_persistent_bytetrack_configuration():
    result = SimpleNamespace(boxes=None)
    calls = []

    class FakeModel:
        def track(self, **kwargs):
            calls.append(kwargs)
            return [result]

    tracker = ObjectTracker(FakeModel(), device="cpu")
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    objects, returned = tracker.track(frame)
    assert objects == []
    assert returned is result
    assert calls[0]["source"] is frame
    assert calls[0]["persist"] is True
    assert calls[0]["tracker"] == "bytetrack.yaml"
    assert calls[0]["imgsz"] == 640
    assert calls[0]["conf"] == 0.3
    assert calls[0]["iou"] == 0.7
    assert calls[0]["device"] == "cpu"
