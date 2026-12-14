from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ultralytics.engine.results import Results

from src.common.counting.model import TrackedObject
from src.common.tracking import TrackMatch
from src.yolo.counting.tracker import ObjectTracker


@pytest.mark.parametrize("boxes", [None, SimpleNamespace(id=None)])
def test_no_tracking_ids(boxes):
    assert ObjectTracker(model=None).extract_objects(SimpleNamespace(boxes=boxes)) == []


def test_extract_tracking_objects():
    boxes = SimpleNamespace(id=torch.tensor([7., 9.]),
        xyxy=torch.tensor([[10., 20., 30., 40.], [1., 2., 3., 4.]]),
        conf=torch.tensor([0.95, 0.8]))
    objects = ObjectTracker(model=None).extract_objects(SimpleNamespace(boxes=boxes))
    assert [o.track_id for o in objects] == [7, 9]
    assert objects[0].center_x == 20
    assert objects[0].confidence == pytest.approx(.95)


def test_shared_tracker_preserves_masks_and_prediction_arguments():
    frame = np.zeros((32, 32, 3), np.uint8)
    masks = torch.stack([torch.zeros((32,32)), torch.ones((32,32))])
    result = Results(frame, "synthetic", {0:"lemon"},
                     boxes=torch.tensor([[1.,2.,5.,6.,.9,0.],[8.,9.,18.,19.,.8,0.]]),
                     masks=masks)
    calls = []
    def predict(**kwargs):
        calls.append(kwargs)
        return [result]
    def update(detections, image):
        assert image is frame and len(detections) == 2
        assert detections[1].confidence == pytest.approx(.8)
        return [TrackMatch(TrackedObject(9,8,9,18,19,.8),1,0)]
    tracker = ObjectTracker(SimpleNamespace(predict=predict), tracker=SimpleNamespace(update=update))
    objects, returned = tracker.track(frame)
    assert [o.track_id for o in objects] == [9]
    assert returned.boxes.id.tolist() == [9.]
    assert returned.masks.data.shape[0] == 1
    assert torch.equal(returned.masks.data[0], masks[1])
    assert calls[0]["source"] is frame and calls[0]["imgsz"] == 640
    assert calls[0]["conf"] == .3 and calls[0]["iou"] == .7
    assert calls[0]["device"] == "cpu"


def test_empty_detections_still_advance_tracker():
    frame = np.zeros((16,16,3), np.uint8)
    result = Results(frame, "empty", {0:"lemon"}, boxes=torch.empty((0,6)))
    calls = []
    def update(detections, image):
        calls.append(detections)
        return []
    tracker = ObjectTracker(SimpleNamespace(predict=lambda **kwargs: [result]),
                            tracker=SimpleNamespace(update=update))
    assert tracker.track(frame) == ([], result)
    assert calls == [[]]
