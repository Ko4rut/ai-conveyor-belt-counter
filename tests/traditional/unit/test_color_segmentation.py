import numpy as np
import pytest

from configs.traditional.segmentation import ColorSegmentationConfig, HSVCalibrationConfig
from src.traditional.segmentation import ColorSegmentor
from src.traditional.segmentation.calibration import HSVSampleExtractor, HSVThresholdEstimator


@pytest.mark.parametrize("lower,upper", [
    ((-1, 0, 0), (90, 255, 255)),
    ((0, 0, 0), (180, 255, 255)),
    ((50, 0, 0), (49, 255, 255)),
    ((0, 0), (90, 255, 255)),
    ((0, 2.5, 0), (90, 255, 255)),
])
def test_invalid_bounds(lower, upper):
    with pytest.raises(ValueError):
        ColorSegmentationConfig(lower, upper)


def test_segment_inclusive_bounds():
    segmentor = ColorSegmentor(ColorSegmentationConfig((25, 60, 40), (85, 255, 255)))
    image = np.array([[[25, 60, 40], [85, 255, 255], [24, 60, 40],
                       [45, 59, 180], [45, 150, 39]]], dtype=np.uint8)
    mask = segmentor.segment(image)
    assert mask.dtype == np.uint8
    np.testing.assert_array_equal(mask, [[255, 255, 0, 0, 0]])


@pytest.mark.parametrize("image", [np.zeros((2, 2)), np.zeros((0, 0, 3), np.uint8),
                                  np.zeros((2, 2, 3), np.float32)])
def test_invalid_image(image):
    segmentor = ColorSegmentor(ColorSegmentationConfig((0, 0, 0), (179, 255, 255)))
    with pytest.raises(ValueError):
        segmentor.segment(image)


def test_extract_foreground_only_and_reproducible_cap():
    hsv = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
    mask = np.zeros((3, 4), np.uint8)
    mask[1:] = 255
    config = HSVCalibrationConfig(max_pixels_per_image=3)
    first = HSVSampleExtractor(config).extract(hsv, mask)
    second = HSVSampleExtractor(config).extract(hsv, mask)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (3, 3)
    assert {tuple(row) for row in first} <= {tuple(row) for row in hsv[1:].reshape(-1, 3)}


def test_percentiles_and_rounding():
    pixels = np.array([[20, 40, 60], [30, 80, 100]], np.uint8)
    result = HSVThresholdEstimator(HSVCalibrationConfig(
        lower_percentile=25, upper_percentile=75
    )).estimate(pixels)
    assert result.lower_bound == (22, 50, 70)
    assert result.upper_bound == (28, 70, 90)
    with pytest.raises(ValueError):
        HSVThresholdEstimator(HSVCalibrationConfig()).estimate(pixels[:0])
