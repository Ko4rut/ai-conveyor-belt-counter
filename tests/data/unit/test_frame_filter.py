import numpy as np
import pytest

from configs.filtering import FilteringConfig
from src.data.filters.frame_filter import FrameFilter


def make_filter(**kwargs):
    return FrameFilter(FilteringConfig(
        similarity_image_size=(64, 48), **kwargs
    ))


def test_first_frame_has_no_reference(frame_factory, pattern_image):
    frame_filter = make_filter(enable_duplicate_filter=True)
    frame = frame_factory()
    result = frame_filter.filter_frame(frame, pattern_image)

    assert result.accepted is True
    assert result.reason == "accepted"
    assert result.similarity_score is None
    assert result.reference_image is None
    assert result.output_path is None
    assert frame_filter.reference_frame == frame


def test_blurry_frame_rejected_without_updating_reference(frame_factory, pattern_image):
    frame_filter = make_filter(enable_blur_filter=True)
    first = frame_factory()
    frame_filter.filter_frame(first, pattern_image)

    flat = np.full_like(pattern_image, 128)
    result = frame_filter.filter_frame(frame_factory(20), flat)
    assert result.accepted is False
    assert result.reason == "blurry"
    assert result.similarity_score is None
    assert result.blur_score == pytest.approx(0)
    assert frame_filter.reference_frame == first


def test_duplicate_rejected_reference_is_last_accepted(frame_factory, pattern_image):
    frame_filter = make_filter(enable_duplicate_filter=True)
    first = frame_factory()
    frame_filter.filter_frame(first, pattern_image)

    duplicate = frame_filter.filter_frame(frame_factory(20), pattern_image.copy())
    assert duplicate.accepted is False
    assert duplicate.reason == "duplicate"
    assert duplicate.similarity_score == pytest.approx(1.0)
    assert duplicate.reference_image == first.image_path
    assert frame_filter.reference_frame == first

    # Frame mới phải so với frame đầu, không phải frame bị loại.
    third = frame_factory(40)
    changed = frame_filter.filter_frame(third, 255 - pattern_image)
    assert changed.accepted is True
    assert changed.reference_image == first.image_path
    assert frame_filter.reference_frame == third


def test_disabled_filters_keep_images_but_calculate_scores(frame_factory, pattern_image):
    frame_filter = make_filter(enable_blur_filter=False, enable_duplicate_filter=False)
    flat = np.full_like(pattern_image, 128)
    first = frame_factory()
    result1 = frame_filter.filter_frame(first, flat)
    result2 = frame_filter.filter_frame(frame_factory(20), flat.copy())

    assert result1.accepted is True
    assert result2.accepted is True
    assert result2.blur_score == pytest.approx(0)
    assert result2.similarity_score == pytest.approx(1)
    assert result2.reference_image == first.image_path


def test_new_video_resets_reference(frame_factory, pattern_image):
    frame_filter = make_filter(enable_duplicate_filter=True)
    frame_filter.filter_frame(frame_factory(source_video="a.mp4"), pattern_image)
    result = frame_filter.filter_frame(
        frame_factory(source_video="b.mp4"), pattern_image.copy()
    )
    assert result.accepted is True
    assert result.reference_image is None
    assert result.similarity_score is None


def test_explicit_reset(frame_factory, pattern_image):
    frame_filter = make_filter(enable_duplicate_filter=True)
    frame = frame_factory()
    frame_filter.filter_frame(frame, pattern_image)
    frame_filter.reset()

    assert frame_filter.reference_frame is None
    assert frame_filter.reference_image is None
    assert frame_filter.filter_frame(frame, pattern_image).accepted is True


def test_reference_pixels_are_independent_copy(frame_factory, pattern_image):
    frame_filter = make_filter()
    original = pattern_image.copy()
    frame_filter.filter_frame(frame_factory(), pattern_image)
    pattern_image[:] = 0
    assert np.array_equal(frame_filter.reference_image, original)
