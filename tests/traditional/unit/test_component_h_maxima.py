import numpy as np
import pytest

from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.traditional.instance_separation.component_h_maxima import ComponentHMaximaMarkerExtractor
from src.traditional.instance_separation.distance_transform import DistanceTransform
from src.traditional.instance_separation.marker_suppressor import MarkerSuppressor


def _cases():
    # Nested but disconnected component: the inner peak must not influence
    # the reconstruction of the outer ring inside its bounding box.
    nested = np.zeros((13, 13), np.float32)
    nested[1:12, 1:12] = 5
    nested[3:10, 3:10] = 0
    nested[5:8, 5:8] = 2
    nested[6, 6] = 7
    mask = np.zeros((48, 64), np.uint8)
    mask[0:15, 0:15] = 255
    mask[8:22, 11:27] = 255
    mask[32:37, 30:36] = 255
    mask[43:48, 60:64] = 255
    rng = np.random.default_rng(42)
    random_map = rng.uniform(0, 12, (32, 48)).astype(np.float32)
    random_map[rng.random(random_map.shape) < 0.65] = 0
    return [
        np.zeros((4, 5), np.float32),
        np.array([[5]], np.float32),
        np.array([[0, 5, 3, 4, 1, 0]], np.float32),
        np.array([[1, 0, 2, 0, 5, 5, 0]], np.float32),
        np.array([[5, 0, 0], [0, 4, 0], [0, 0, 1]], np.float32),
        nested,
        DistanceTransform().process(mask),
        random_map,
    ]


@pytest.mark.parametrize("height", [0.5, 1., 2.5, 5., 10., 20.])
@pytest.mark.parametrize("fallback", [False, True])
def test_component_h_maxima_identical_labels(height, fallback):
    cfg = MarkerSuppressionConfig(h_maxima_height=height, ensure_component_seed=fallback)
    original = MarkerSuppressor(cfg)
    optimized = ComponentHMaximaMarkerExtractor(cfg)
    for distance in _cases():
        before = distance.copy()
        expected = original.process(distance)
        actual = optimized.process(distance)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(distance, before)
        assert actual.dtype == np.int32 and not np.any(actual[distance == 0])


@pytest.mark.parametrize("kwargs", [
    {"h_maxima_height": 0},
    {"h_maxima_height": 5, "gaussian_sigma": 1},
    {"h_maxima_height": 5, "min_peak_distance": 3},
    {"h_maxima_height": 5, "adaptive_peak_factor": 1},
    {"h_maxima_height": 5, "neighborhood_size": 5},
])
def test_reject_unsupported_controls(kwargs):
    with pytest.raises(ValueError, match="pure H-maxima"):
        ComponentHMaximaMarkerExtractor(MarkerSuppressionConfig(**kwargs))
