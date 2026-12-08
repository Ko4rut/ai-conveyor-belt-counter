import cv2
import numpy as np
import pytest

from configs.traditional.preprocessing import PreprocessingConfig
from src.traditional.preprocessing import ImagePreprocessor, PreprocessingResult


@pytest.fixture
def frame():
    """Ảnh BGR có độ sáng thay đổi và vùng biên rõ ràng."""
    image = np.full((32, 48, 3), (30, 100, 60), dtype=np.uint8)
    image[:, 24:] = (60, 180, 90)
    return image


def test_default_config():
    preprocessor = ImagePreprocessor()
    assert preprocessor.config == PreprocessingConfig()
    assert preprocessor.config.apply_clahe is False


def test_custom_config_is_used():
    config = PreprocessingConfig(blur_kernel_size=3, blur_sigma=1.2)
    assert ImagePreprocessor(config).config is config


def test_validate_valid_frame(frame):
    assert ImagePreprocessor.validate_frame(frame) is None


@pytest.mark.parametrize(
    "invalid_frame, message",
    [
        (None, "NumPy array"),
        ([], "NumPy array"),
        (np.empty((0, 10, 3), dtype=np.uint8), "must not be empty"),
        (np.zeros((10, 10), dtype=np.uint8), "3 dimensions"),
        (np.zeros((1, 10, 10, 3), dtype=np.uint8), "3 dimensions"),
        (np.zeros((10, 10, 1), dtype=np.uint8), "3 color channels"),
        (np.zeros((10, 10, 4), dtype=np.uint8), "3 color channels"),
        (np.zeros((10, 10, 3), dtype=np.float32), "dtype must be uint8"),
    ],
)
def test_validate_invalid_frame(invalid_frame, message):
    with pytest.raises(ValueError, match=message):
        ImagePreprocessor.validate_frame(invalid_frame)


@pytest.mark.parametrize("kernel_size, sigma", [(3, 0.0), (5, 1.2), (7, 2.0)])
def test_gaussian_blur_respects_config(frame, kernel_size, sigma):
    original = frame.copy()
    config = PreprocessingConfig(blur_kernel_size=kernel_size, blur_sigma=sigma)
    actual = ImagePreprocessor(config).apply_gaussian_blur(frame)
    expected = cv2.GaussianBlur(original, (kernel_size, kernel_size), sigma)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(frame, original)
    assert actual.shape == frame.shape
    assert actual.dtype == frame.dtype


def test_gaussian_blur_kernel_one_returns_independent_copy(frame):
    config = PreprocessingConfig(blur_kernel_size=1)
    result = ImagePreprocessor(config).apply_gaussian_blur(frame)
    np.testing.assert_array_equal(result, frame)
    assert not np.shares_memory(result, frame)


@pytest.mark.parametrize(
    "bgr, hsv",
    [((0, 0, 255), (0, 255, 255)), ((0, 255, 0), (60, 255, 255)),
     ((255, 0, 0), (120, 255, 255)), ((0, 255, 255), (30, 255, 255)),
     ((128, 128, 128), (0, 0, 128)), ((0, 0, 0), (0, 0, 0))],
)
def test_convert_to_hsv_known_colors(bgr, hsv):
    image = np.full((4, 6, 3), bgr, dtype=np.uint8)
    original = image.copy()
    result = ImagePreprocessor.convert_to_hsv(image)
    np.testing.assert_array_equal(result, np.full_like(image, hsv))
    np.testing.assert_array_equal(image, original)
    assert result.dtype == np.uint8


def test_clahe_disabled_returns_independent_copy(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    result = ImagePreprocessor().apply_clahe(hsv)
    np.testing.assert_array_equal(result, hsv)
    assert not np.shares_memory(result, hsv)


def test_clahe_enabled_preserves_hue_and_saturation(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    original = hsv.copy()
    config = PreprocessingConfig(apply_clahe=True, clahe_clip_limit=3.0,
                                 clahe_tile_grid_size=(4, 4))
    result = ImagePreprocessor(config).apply_clahe(hsv)
    reference = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
    expected_value = reference.apply(original[:, :, 2])
    np.testing.assert_array_equal(result[:, :, :2], original[:, :, :2])
    np.testing.assert_array_equal(result[:, :, 2], expected_value)
    np.testing.assert_array_equal(hsv, original)
    assert result.shape == hsv.shape
    assert result.dtype == np.uint8
    assert not np.array_equal(result[:, :, 2], original[:, :, 2])


@pytest.mark.parametrize("apply_clahe", [False, True])
def test_process_matches_individual_steps(frame, apply_clahe):
    config = PreprocessingConfig(apply_clahe=apply_clahe)
    preprocessor = ImagePreprocessor(config)
    original = frame.copy()
    expected_blurred = preprocessor.apply_gaussian_blur(frame)
    expected_hsv = preprocessor.convert_to_hsv(expected_blurred)
    if apply_clahe:
        expected_hsv = preprocessor.apply_clahe(expected_hsv)

    result = preprocessor.process(frame)

    assert isinstance(result, PreprocessingResult)
    np.testing.assert_array_equal(result.blurred_bgr, expected_blurred)
    np.testing.assert_array_equal(result.hsv, expected_hsv)
    np.testing.assert_array_equal(frame, original)


def test_process_rejects_invalid_frame_before_blur(monkeypatch):
    preprocessor = ImagePreprocessor()

    def unexpected_blur(frame):
        pytest.fail("Blur must not run for an invalid frame")

    monkeypatch.setattr(preprocessor, "apply_gaussian_blur", unexpected_blur)
    with pytest.raises(ValueError, match="NumPy array"):
        preprocessor.process(None)
