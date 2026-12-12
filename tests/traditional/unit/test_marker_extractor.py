import cv2
import numpy as np
import pytest

from configs.traditional.instance_separation import MarkerExtractionConfig
from src.traditional.instance_separation import DistanceTransform, MarkerExtractor


@pytest.mark.parametrize("distance", [None, [], np.empty((0, 3), np.float32),
    np.zeros((3, 3, 1), np.float32), np.zeros((3, 3), np.uint8),
    np.zeros((3, 3), np.float64), np.array([[-1]], np.float32),
    np.array([[np.nan]], np.float32), np.array([[np.inf]], np.float32)])
def test_invalid_distance_map(distance):
    with pytest.raises(ValueError):
        MarkerExtractor().process(distance)


@pytest.mark.parametrize("kwargs", [{"neighborhood_size": 1}, {"neighborhood_size": 4},
    {"neighborhood_size": True}, {"neighborhood_size": 3.0}, {"connectivity": 6},
    {"connectivity": 8.0}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MarkerExtractionConfig(**kwargs)


def test_single_peak():
    d = np.array([[1, 2, 1], [2, 3, 2], [1, 2, 1]], np.float32)
    result = MarkerExtractor().process(d)
    expected = np.zeros(d.shape, np.int32)
    expected[1, 1] = 1
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == np.int32


def test_plateau_is_one_seed_region():
    d = np.zeros((6, 6), np.float32)
    d[2:4, 2:4] = 3
    expected = np.zeros_like(d, dtype=np.int32)
    expected[2:4, 2:4] = 1
    np.testing.assert_array_equal(MarkerExtractor().process(d), expected)


def test_two_unequal_peaks_are_both_retained():
    d = np.array([[0, 0, 0, 0, 0], [0, 9, 1, 2, 0], [0, 0, 0, 0, 0]], np.float32)
    labels = MarkerExtractor().process(d)
    assert labels.max() == 2
    assert labels[1, 1] > 0 and labels[1, 3] > 0
    assert labels[1, 1] != labels[1, 3]


def test_diagonal_plateau_connectivity():
    d = np.zeros((4, 4), np.float32)
    d[1, 1] = d[2, 2] = 2
    assert MarkerExtractor().process(d).max() == 1
    assert MarkerExtractor(MarkerExtractionConfig(connectivity=4)).process(d).max() == 2


def test_empty_foreground_and_single_pixel():
    assert not MarkerExtractor().process(np.zeros((5, 7), np.float32)).any()
    np.testing.assert_array_equal(MarkerExtractor().process(np.array([[2]], np.float32)), [[1]])


def test_larger_neighborhood_suppresses_nearby_lower_peak():
    d = np.array([[9, 1, 2]], np.float32)
    assert MarkerExtractor().process(d).max() == 2
    assert MarkerExtractor(MarkerExtractionConfig(neighborhood_size=5)).process(d).max() == 1


def test_distance_transform_integration_touching_circles():
    mask = np.zeros((81, 121), np.uint8)
    cv2.circle(mask, (36, 40), 23, 255, -1)
    cv2.circle(mask, (78, 40), 23, 255, -1)
    assert cv2.connectedComponents(mask)[0] == 2
    d = DistanceTransform().process(mask)
    labels = MarkerExtractor().process(d)
    assert labels.max() == 2
    assert labels[40, 36] > 0 and labels[40, 78] > 0
    assert labels[40, 36] != labels[40, 78]
    assert np.all(labels[mask == 0] == 0)


def test_noncontiguous_input_unchanged_and_repeatable():
    d = np.zeros((5, 10), np.float32)[:, ::2]
    d[2, 2] = 4
    original = d.copy()
    extractor = MarkerExtractor()
    result = extractor.process(d)
    np.testing.assert_array_equal(result, extractor.process(d.copy()))
    np.testing.assert_array_equal(d, original)
    assert not np.shares_memory(result, d)
