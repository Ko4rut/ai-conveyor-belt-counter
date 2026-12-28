import cv2
import numpy as np
import pytest

from configs.traditional.shape_refinement import ShapeRefinementConfig
from src.traditional.shape_refinement import ShapeRefiner


def test_empty_foreground_and_disabled_identity():
    empty = np.zeros((64, 64), np.uint8)
    np.testing.assert_array_equal(ShapeRefiner().process(empty), empty)
    mask = empty.copy()
    mask[10:30, 10:30] = 255
    mask[10:14, 17:20] = 0
    np.testing.assert_array_equal(
        ShapeRefiner(ShapeRefinementConfig(recover_hull=False)).process(mask), mask
    )


def test_small_concavity_recovery_preserves_input():
    mask = np.zeros((64, 64), np.uint8)
    cv2.circle(mask, (32, 32), 18, 255, -1)
    mask[12:24, 29:36] = 0
    original = mask.copy()
    result = ShapeRefiner().process(mask)
    assert result.dtype == np.uint8 and result.shape == mask.shape
    assert np.count_nonzero(result) > np.count_nonzero(mask)
    assert np.all(result[mask != 0] == 255)
    np.testing.assert_array_equal(mask, original)


def test_large_concavity_is_not_filled():
    mask = np.zeros((80, 80), np.uint8)
    cv2.circle(mask, (40, 40), 25, 255, -1)
    mask[:40, 25:56] = 0
    config = ShapeRefinementConfig(max_added_fraction=0.01)
    np.testing.assert_array_equal(ShapeRefiner(config).process(mask), mask)


def test_border_component_is_unchanged():
    mask = np.zeros((64, 64), np.uint8)
    cv2.circle(mask, (0, 32), 18, 255, -1)
    np.testing.assert_array_equal(ShapeRefiner().process(mask), mask)


def test_recovery_does_not_merge_components():
    mask = np.zeros((64, 64), np.uint8)
    cv2.rectangle(mask, (12, 12), (42, 42), 255, -1)
    mask[12:26, 23:32] = 0
    mask[16:20, 26:29] = 255
    cfg = ShapeRefinementConfig(max_added_fraction=0.4, min_hull_circularity=0.5)
    result = ShapeRefiner(cfg).process(mask)
    assert cv2.connectedComponents(result)[0] == cv2.connectedComponents(mask)[0]
    assert result[20, 27] == 0


def test_shape_filter_is_opt_in():
    mask = np.zeros((100, 100), np.uint8)
    cv2.rectangle(mask, (5, 10), (90, 14), 255, -1)
    cv2.circle(mask, (50, 60), 15, 255, -1)
    cfg = ShapeRefinementConfig(recover_hull=False, min_component_circularity=0.4)
    result = ShapeRefiner(cfg).process(mask)
    assert result[12, 40] == 0 and result[60, 50] == 255
    assert ShapeRefiner().process(mask)[12, 40] == 255


@pytest.mark.parametrize("mask", [
    np.zeros((3, 3), np.float32),
    np.zeros((0, 3), np.uint8),
    np.full((3, 3), 1, np.uint8),
])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        ShapeRefiner().process(mask)


@pytest.mark.parametrize("kwargs", [
    {"max_added_fraction": -1}, {"min_hull_circularity": 2},
    {"max_aspect_ratio": 0.5}, {"min_component_circularity": float("nan")},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ShapeRefinementConfig(**kwargs)
