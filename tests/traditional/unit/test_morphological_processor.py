import cv2
import numpy as np
import pytest

from configs.traditional.morphology import MorphologyConfig
from src.traditional.morphology import MorphologicalProcessor


@pytest.fixture
def mask():
    image = np.zeros((21, 21), dtype=np.uint8)
    image[5:16, 5:16] = 255
    image[10, 10] = 0
    image[2, 2] = 255
    return image


@pytest.mark.parametrize("kwargs", [
    {"kernel_size": 0}, {"kernel_size": 4}, {"kernel_size": True},
    {"kernel_shape": "unknown"}, {"opening_iterations": -1},
    {"closing_iterations": 1.5},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        MorphologyConfig(**kwargs)


@pytest.mark.parametrize("shape,opencv_shape", [
    ("rectangle", cv2.MORPH_RECT), ("cross", cv2.MORPH_CROSS),
    ("ellipse", cv2.MORPH_ELLIPSE),
])
def test_kernel(shape, opencv_shape):
    processor = MorphologicalProcessor(MorphologyConfig(kernel_shape=shape, kernel_size=5))
    expected = cv2.getStructuringElement(opencv_shape, (5, 5))
    np.testing.assert_array_equal(processor.kernel, expected)
    kernel = processor.kernel
    kernel[:] = 0
    np.testing.assert_array_equal(processor.kernel, expected)


def test_opening_removes_noise(mask):
    processor = MorphologicalProcessor(MorphologyConfig(kernel_shape="rectangle"))
    result = processor.opening(mask)
    assert result[2, 2] == 0
    assert result[7, 7] == 255


def test_closing_fills_hole(mask):
    processor = MorphologicalProcessor(MorphologyConfig(kernel_shape="rectangle"))
    result = processor.closing(mask)
    assert result[10, 10] == 255


def test_erosion_and_dilation(mask):
    processor = MorphologicalProcessor()
    assert np.count_nonzero(processor.erode(mask)) < np.count_nonzero(mask)
    assert np.count_nonzero(processor.dilate(mask)) > np.count_nonzero(mask)


def test_process_order_and_contract(mask):
    processor = MorphologicalProcessor(MorphologyConfig(kernel_shape="rectangle"))
    original = mask.copy()
    result = processor.process(mask)
    expected = processor.closing(processor.opening(mask))
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(mask, original)
    assert result.shape == mask.shape
    assert result.dtype == np.uint8
    assert set(np.unique(result)) <= {0, 255}
    assert result[2, 2] == 0
    assert result[10, 10] == 255


def test_disabled_is_identity_copy(mask):
    processor = MorphologicalProcessor(MorphologyConfig(
        opening_iterations=0, closing_iterations=0
    ))
    result = processor.process(mask)
    np.testing.assert_array_equal(result, mask)
    assert not np.shares_memory(result, mask)


@pytest.mark.parametrize("mask", [
    np.zeros((2, 2, 3), np.uint8), np.zeros((0, 0), np.uint8),
    np.zeros((2, 2), np.float32), np.full((2, 2), 127, np.uint8),
    None,
])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        MorphologicalProcessor().process(mask)


@pytest.mark.parametrize("value", [0, 255])
def test_uniform_masks(value):
    mask = np.full((9, 9), value, np.uint8)
    np.testing.assert_array_equal(MorphologicalProcessor().process(mask), mask)


def test_negative_iterations(mask):
    with pytest.raises(ValueError):
        MorphologicalProcessor().opening(mask, -1)
