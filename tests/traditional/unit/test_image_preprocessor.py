import cv2
import numpy as np
import pytest

from configs.traditional.preprocessing import PreprocessingConfig
from src.traditional.preprocessing import ImagePreprocessor


def test_preserves_input_and_shape():
    frame = np.random.default_rng(42).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    original = frame.copy()
    result = ImagePreprocessor().process(frame)
    assert np.array_equal(frame, original)
    for image in (result.blurred_bgr, result.hsv):
        assert image.shape == frame.shape
        assert image.dtype == np.uint8
        assert not np.shares_memory(image, frame)
    assert np.array_equal(result.hsv, cv2.cvtColor(result.blurred_bgr, cv2.COLOR_BGR2HSV))


def test_gaussian_blur_reduces_impulse():
    frame = np.zeros((21, 21, 3), dtype=np.uint8)
    frame[10, 10] = 255
    result = ImagePreprocessor().process(frame)
    assert 0 < result.blurred_bgr[10, 10, 0] < 255
    assert result.blurred_bgr[10, 9, 0] > 0


def test_known_green_hue_without_blur():
    frame = np.full((8, 8, 3), (0, 255, 0), dtype=np.uint8)
    result = ImagePreprocessor(PreprocessingConfig(blur_kernel_size=1)).process(frame)
    assert np.all(result.hsv == (60, 255, 255))
    assert not np.shares_memory(result.blurred_bgr, frame)


def test_clahe_changes_only_value_channel():
    frame = np.full((64, 64, 3), (30, 100, 60), dtype=np.uint8)
    normal = ImagePreprocessor().process(frame)
    enhanced = ImagePreprocessor(PreprocessingConfig(apply_clahe=True)).process(frame)
    assert np.array_equal(normal.hsv[:, :, :2], enhanced.hsv[:, :, :2])
    assert not np.array_equal(normal.hsv[:, :, 2], enhanced.hsv[:, :, 2])


@pytest.mark.parametrize("frame", [None, np.zeros((8, 8), np.uint8),
    np.zeros((8, 8, 4), np.uint8), np.zeros((0, 8, 3), np.uint8),
    np.zeros((8, 8, 3), np.float32)])
def test_invalid_frames(frame):
    with pytest.raises(ValueError):
        ImagePreprocessor().process(frame)


@pytest.mark.parametrize("kwargs", [{"blur_kernel_size": 0}, {"blur_kernel_size": 4},
    {"blur_sigma": -1}, {"blur_sigma": float("nan")},
    {"clahe_clip_limit": 0}, {"clahe_tile_grid_size": (0, 8)}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        PreprocessingConfig(**kwargs)
