import cv2
import numpy as np
import pytest

from configs.traditional.instance_separation import DistanceTransformConfig
from src.traditional.instance_separation import DistanceTransform


@pytest.mark.parametrize("mask", [None, [], np.zeros((0, 3), np.uint8),
    np.zeros((3, 3, 3), np.uint8), np.zeros((3, 3), np.float32),
    np.full((3, 3), 1, np.uint8)])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        DistanceTransform().process(mask)


@pytest.mark.parametrize("size", [1, 2, 7, True, 5.0])
def test_invalid_config(size):
    with pytest.raises(ValueError):
        DistanceTransformConfig(mask_size=size)


@pytest.mark.parametrize("size", [0, 3, 5])
def test_contract(size):
    mask = np.zeros((13, 15), np.uint8)
    mask[3:10, 4:11] = 255
    original = mask.copy()
    result = DistanceTransform(DistanceTransformConfig(size)).process(mask)
    assert result.shape == mask.shape and result.dtype == np.float32
    assert np.all(result[mask == 0] == 0)
    assert np.all(result[mask == 255] > 0)
    assert result[6, 7] > result[3, 4]
    np.testing.assert_array_equal(mask, original)
    assert not np.shares_memory(mask, result)


def test_exact_distance_against_brute_force():
    mask = np.array([[255, 255, 0, 255], [255, 255, 255, 255],
                     [0, 255, 255, 255]], dtype=np.uint8)
    padded = np.pad(mask, 1)
    background = np.argwhere(padded == 0)
    expected = np.array([[np.min(np.linalg.norm(background - [y + 1, x + 1], axis=1))
                          for x in range(mask.shape[1])] for y in range(mask.shape[0])])
    np.testing.assert_allclose(DistanceTransform().process(mask), expected, atol=1e-6)


def test_all_background():
    assert np.all(DistanceTransform().process(np.zeros((7, 9), np.uint8)) == 0)


def test_all_foreground_has_finite_distance_to_exterior():
    mask = np.full((5, 5), 255, np.uint8)
    expected = [[1, 1, 1, 1, 1], [1, 2, 2, 2, 1], [1, 2, 3, 2, 1],
                [1, 2, 2, 2, 1], [1, 1, 1, 1, 1]]
    np.testing.assert_allclose(DistanceTransform().process(mask), expected)


def test_touching_circles_have_distinct_peaks():
    mask = np.zeros((81, 121), np.uint8)
    cv2.circle(mask, (36, 40), 23, 255, -1)
    cv2.circle(mask, (78, 40), 23, 255, -1)
    assert cv2.connectedComponents(mask)[0] == 2
    result = DistanceTransform().process(mask)
    assert result[40, 36] > result[40, 57] > 0
    assert result[40, 78] > result[40, 57]


def test_non_contiguous_mask():
    mask = np.full((9, 18), 255, np.uint8)[:, ::2]
    np.testing.assert_array_equal(DistanceTransform().process(mask),
                                  DistanceTransform().process(mask.copy()))
