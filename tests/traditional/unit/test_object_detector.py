from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from src.traditional.object_detection import Detection, ObjectDetector


@pytest.mark.parametrize("labels", [None, [], np.empty((0, 2), np.int32),
    np.zeros((2, 2, 1), np.int32), np.zeros((2, 2), np.uint8),
    np.zeros((2, 2), np.int64), np.zeros((2, 2), np.float32),
    np.array([[-1]], np.int32)])
def test_invalid_input(labels):
    with pytest.raises(ValueError):
        ObjectDetector().process(labels)


def test_geometry_xy_and_exclusive_bounds():
    labels = np.zeros((8, 12), np.int32)
    labels[2:5, 7:11] = 3
    detection, = ObjectDetector().process(labels)
    assert detection == Detection(3, (7, 2, 11, 5), (8.5, 3.0), 12)
    assert (detection.width, detection.height) == (4, 3)
    with pytest.raises(FrozenInstanceError):
        detection.area = 0


def test_empty_foreground():
    assert ObjectDetector().process(np.zeros((3, 4), np.int32)) == []


def test_touching_different_labels_and_sparse_ids():
    labels = np.array([[0, 7, 42], [0, 7, 42]], np.int32)
    assert ObjectDetector().process(labels) == [
        Detection(7, (1, 0, 2, 2), (1.0, 0.5), 2),
        Detection(42, (2, 0, 3, 2), (2.0, 0.5), 2),
    ]


def test_full_foreground_no_background_label():
    labels = np.full((2, 3), 8, np.int32)
    assert ObjectDetector().process(labels) == [Detection(8, (0, 0, 3, 2), (1.0, 0.5), 6)]


def test_disconnected_same_label_is_one_detection():
    labels = np.array([[9, 0, 9]], np.int32)
    assert ObjectDetector().process(labels) == [Detection(9, (0, 0, 3, 1), (1.0, 0.0), 2)]


def test_noncontiguous_single_pixel_and_no_mutation():
    labels = np.zeros((6, 10), np.int32)[:, ::2]
    labels[5, 4] = 12
    original = labels.copy()
    detector = ObjectDetector()
    assert detector.process(labels) == [Detection(12, (4, 5, 5, 6), (4.0, 5.0), 1)]
    assert detector.process(labels) == detector.process(original)
    np.testing.assert_array_equal(labels, original)


def test_reject_extreme_sparse_id_before_regionprops(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unsafe label map reached regionprops")
    monkeypatch.setattr("src.traditional.object_detection.object_detector.regionprops", forbidden)
    with pytest.raises(ValueError, match="safe limit"):
        ObjectDetector().process(np.array([[0, 2147483647]], dtype=np.int32))


@pytest.mark.parametrize("seed", range(5))
def test_direct_extraction_matches_old_compaction(seed):
    from skimage.measure import regionprops

    rng = np.random.default_rng(seed)
    labels = rng.choice(np.array([0, 1, 7, 42, 300], np.int32), size=(40, 50))
    ids, inverse = np.unique(labels, return_inverse=True)
    offset = int(ids[0] != 0)
    compact = (inverse.reshape(labels.shape) + offset).astype(np.int32)
    expected = []
    for region in regionprops(compact):
        y0, x0, y1, x1 = region.bbox
        cy, cx = region.centroid
        expected.append(Detection(int(ids[region.label - offset]),
                                  (x0, y0, x1, y1), (float(cx), float(cy)),
                                  int(region.area)))
    original = labels.copy()
    assert ObjectDetector().process(labels) == expected
    np.testing.assert_array_equal(labels, original)


def test_no_compaction_timing():
    from src.common.profiling import Timer

    timer = Timer()
    ObjectDetector(timer=timer).process(np.array([[0, 7]], np.int32))
    assert set(timer.summary()) == {"detection.validate", "detection.region_properties"}
