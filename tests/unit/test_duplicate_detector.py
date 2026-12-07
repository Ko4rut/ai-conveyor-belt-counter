import numpy as np
import pytest

from configs.filtering import FilteringConfig
from src.data.filters.duplicate_detector import DuplicateDetector


@pytest.fixture
def detector():
    return DuplicateDetector(FilteringConfig(
        similarity_image_size=(64, 48), similarity_threshold=0.95
    ))


def test_preprocess_resize_and_grayscale(pattern_image):
    detector = DuplicateDetector(FilteringConfig(similarity_image_size=(32, 24)))
    image = detector.preprocess(pattern_image)

    # OpenCV dùng (width, height), NumPy dùng (height, width).
    assert image.shape == (24, 32)
    assert image.dtype == np.uint8
    assert pattern_image.shape == (48, 64, 3)


def test_identical_images_have_maximum_similarity(detector, pattern_image):
    score = detector.calculate_score(pattern_image, pattern_image.copy())
    assert score == pytest.approx(1.0)
    assert detector.is_duplicate(score)


def test_different_images_have_lower_similarity(detector, pattern_image):
    inverted = 255 - pattern_image
    score = detector.calculate_score(pattern_image, inverted)
    assert -1.0 <= score < 0.95
    assert not detector.is_duplicate(score)


@pytest.mark.parametrize("score, expected", [
    (0.949, False), (0.95, True), (0.951, True)
])
def test_similarity_threshold_boundary(detector, score, expected):
    assert detector.is_duplicate(score) is expected


@pytest.mark.parametrize("image", [None, np.empty((0, 0, 3), dtype=np.uint8)])
def test_invalid_image_or_reference(detector, pattern_image, image):
    with pytest.raises(ValueError, match="Invalid input image"):
        detector.calculate_score(image, pattern_image)
    with pytest.raises(ValueError, match="Invalid input image"):
        detector.calculate_score(pattern_image, image)
