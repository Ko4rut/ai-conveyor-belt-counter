import cv2
import numpy as np
import pytest

from configs.common.counting import CountingConfig
from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.model import TrackedObject
from src.traditional.counting.visualizer import TraditionalCountingVisualizer


def test_mask_overlay_preserves_background_and_input(monkeypatch):
    frame = np.zeros((12, 16, 3), np.uint8)
    labels = np.zeros((12, 16), np.int32)
    labels[2:4, 2:4] = 1
    labels[6:8, 6:8] = 2147483647
    vis = TraditionalCountingVisualizer(show_boxes=False, show_ids=False, show_masks=True)
    monkeypatch.setattr(vis, "draw_counting_zone", lambda *args: None)
    monkeypatch.setattr(vis, "draw_counts", lambda *args: None)
    out = vis.render(frame, [], TriggerZoneCounter(CountingConfig()), instance_labels=labels)
    assert np.all(out[labels == 0] == 0)
    assert np.any(out[labels == 1] != 0)
    assert np.any(out[labels == 2147483647] != 0)
    assert not np.array_equal(out[2, 2], out[6, 6])
    assert not np.any(frame)


def test_hide_boxes_and_ids_but_show_centroid(monkeypatch):
    vis = TraditionalCountingVisualizer(show_boxes=False, show_ids=False, show_centroids=True)
    calls = []
    monkeypatch.setattr(vis, "draw_counting_zone", lambda *args: None)
    monkeypatch.setattr(vis, "draw_counts", lambda *args: None)
    monkeypatch.setattr(cv2, "rectangle", lambda *args: pytest.fail("unexpected box"))
    monkeypatch.setattr(cv2, "putText", lambda *args: pytest.fail("unexpected ID"))
    monkeypatch.setattr(cv2, "circle", lambda *args: calls.append(args[1]))
    frame = np.zeros((20, 20, 3), np.uint8)
    vis.render(frame, [TrackedObject(7, 1, 1, 10, 10, 1.)],
               TriggerZoneCounter(CountingConfig()), centroids={7: (3., 4.)})
    assert calls == [(3, 4)]


def test_mask_requires_valid_labels():
    with pytest.raises(ValueError, match="labels"):
        TraditionalCountingVisualizer(show_masks=True).render(
            np.zeros((5, 5, 3), np.uint8), [], TriggerZoneCounter(CountingConfig()))
