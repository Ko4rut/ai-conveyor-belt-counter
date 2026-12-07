import cv2
import numpy as np
import pytest

from configs.filtering import FilteringConfig
from src.data.filters.blur_detector import BlurDetector


def test_uniform_image_has_zero_score():
    detector = BlurDetector(FilteringConfig())
    image = np.full((48, 64, 3), 128, dtype=np.uint8)
    assert detector.calculate_score(image) == pytest.approx(0.0)


def test_blurring_reduces_sharpness_score(pattern_image):
    detector = BlurDetector(FilteringConfig())
    blurred = cv2.GaussianBlur(pattern_image, (9, 9), 0)

    # Kiểm tra quan hệ mong đợi thay vì lặp lại công thức trong implementation.
    sharp_score = detector.calculate_score(pattern_image)
    blurred_score = detector.calculate_score(blurred)
    assert isinstance(sharp_score, float)
    assert sharp_score > blurred_score >= 0


@pytest.mark.parametrize("score, expected", [
    (39.9, True), (40.0, False), (40.1, False)
])
def test_blur_threshold_boundary(score, expected):
    detector = BlurDetector(FilteringConfig(blur_threshold=40.0))
    assert detector.is_blurry(score) is expected


@pytest.mark.parametrize("image", [None, np.empty((0, 0, 3), dtype=np.uint8)])
def test_invalid_image(image):
    detector = BlurDetector(FilteringConfig())
    with pytest.raises(ValueError, match="Invalid input image"):
        detector.calculate_score(image)
