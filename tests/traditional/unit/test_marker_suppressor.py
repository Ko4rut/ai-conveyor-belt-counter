import numpy as np
import pytest

from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.traditional.instance_separation.marker_extractor import MarkerExtractor
from src.traditional.instance_separation.marker_suppressor import MarkerSuppressor


def test_no_suppression_matches_baseline():
    d = np.array([[0, 1, 2, 1, 2, 1, 0]], np.float32)
    cfg = MarkerSuppressionConfig(ensure_component_seed=False)
    np.testing.assert_array_equal(MarkerSuppressor(cfg).process(d), MarkerExtractor().process(d))


def test_distance_nms_removes_weaker_peak_same_component():
    d = np.array([[0, 5, 3, 4, 1, 0]], np.float32)
    cfg = MarkerSuppressionConfig(min_peak_distance=3)
    labels = MarkerSuppressor(cfg).process(d)
    assert labels[0, 1] > 0 and labels[0, 3] == 0
    assert len(np.unique(labels[labels > 0])) == 1


def test_adaptive_nms_and_separate_components():
    d = np.array([[0, 5, 0, 4, 0]], np.float32)
    cfg = MarkerSuppressionConfig(min_peak_distance=10, adaptive_peak_factor=2)
    labels = MarkerSuppressor(cfg).process(d)
    assert labels[0, 1] > 0 and labels[0, 3] > 0
    assert labels[0, 1] != labels[0, 3]


def test_h_maxima_removes_shallow_peak():
    d = np.array([[0, 5, 3, 4, 1, 0]], np.float32)
    cfg = MarkerSuppressionConfig(h_maxima_height=2, ensure_component_seed=False)
    labels = MarkerSuppressor(cfg).process(d)
    assert labels[0, 1] > 0 and labels[0, 3] == 0


def test_fallback_preserves_weak_components():
    d = np.array([[0, 1, 0, 2, 0]], np.float32)
    cfg = MarkerSuppressionConfig(h_maxima_height=10)
    labels = MarkerSuppressor(cfg).process(d)
    assert labels[0, 1] > 0 and labels[0, 3] > 0
    assert labels[0, 1] != labels[0, 3]


def test_smoothing_preserves_background_and_input():
    d = np.zeros((21, 21), np.float32)
    d[5:16, 5:16] = 1
    d[10, 10] = 4
    original = d.copy()
    labels = MarkerSuppressor(MarkerSuppressionConfig(gaussian_sigma=1)).process(d)
    assert labels.dtype == np.int32 and labels.shape == d.shape
    assert np.all(labels[d == 0] == 0)
    assert np.any(labels)
    np.testing.assert_array_equal(d, original)


def test_empty_foreground():
    labels = MarkerSuppressor().process(np.zeros((5, 5), np.float32))
    assert not np.any(labels) and labels.dtype == np.int32


@pytest.mark.parametrize("kwargs", [
    {"neighborhood_size": 4}, {"gaussian_sigma": -1},
    {"h_maxima_height": float("nan")}, {"min_peak_distance": -2},
    {"adaptive_peak_factor": True},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MarkerSuppressionConfig(**kwargs)
