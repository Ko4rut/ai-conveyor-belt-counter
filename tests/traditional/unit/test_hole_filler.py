import numpy as np
import pytest

from configs.traditional.morphology import MorphologyConfig
from src.traditional.morphology import HoleFiller, MorphologicalProcessor


def test_fill_large_and_small_holes_without_changing_exterior():
    mask = np.zeros((80, 100), np.uint8)
    mask[5:70, 5:65] = 255
    mask[10:50, 10:45] = 0
    mask[55:58, 55:58] = 0
    mask[15:35, 75:95] = 255
    original = mask.copy()
    expected = mask.copy()
    expected[10:50, 10:45] = 255
    expected[55:58, 55:58] = 255
    actual = HoleFiller().fill(mask)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(mask, original)
    assert actual.dtype == np.uint8
    assert not np.shares_memory(actual, mask)


def test_open_hole_is_not_filled():
    mask = np.zeros((30, 30), np.uint8)
    mask[3:27, 3:27] = 255
    mask[10:20, 10:20] = 0
    mask[3:11, 14] = 0
    np.testing.assert_array_equal(HoleFiller().fill(mask), mask)


def test_diagonal_connection_depends_on_background_connectivity():
    mask = np.full((5, 5), 255, np.uint8)
    mask[0, 0] = mask[1, 1] = mask[2, 2] = 0
    result4 = HoleFiller(4).fill(mask)
    assert result4[0, 0] == 0
    assert result4[1, 1] == result4[2, 2] == 255
    np.testing.assert_array_equal(HoleFiller(8).fill(mask), mask)


def test_all_border_background_regions_remain_black():
    mask = np.full((10, 10), 255, np.uint8)
    mask[:, 0] = mask[:, -1] = 0
    mask[4:6, 4:6] = 0
    expected = mask.copy()
    expected[4:6, 4:6] = 255
    np.testing.assert_array_equal(HoleFiller().fill(mask), expected)


@pytest.mark.parametrize("connectivity", [4, 8])
def test_area_limit_is_inclusive(connectivity):
    mask = np.full((20, 20), 255, np.uint8)
    mask[2:4, 2:4] = 0
    mask[10:13, 10:13] = 0
    result = HoleFiller(connectivity, max_hole_area=4).fill(mask)
    assert np.all(result[2:4, 2:4] == 255)
    assert np.all(result[10:13, 10:13] == 0)


@pytest.mark.parametrize("value", [0, 255])
def test_uniform_masks(value):
    mask = np.full((8, 8), value, np.uint8)
    np.testing.assert_array_equal(HoleFiller().fill(mask), mask)


@pytest.mark.parametrize("mask", [None, np.zeros((0, 0), np.uint8),
    np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), float),
    np.full((2, 2), 1, np.uint8)])
def test_invalid_masks(mask):
    with pytest.raises(ValueError):
        HoleFiller().fill(mask)


@pytest.mark.parametrize("kwargs", [
    {"connectivity": 6}, {"connectivity": 4.0},
    {"max_hole_area": 0}, {"max_hole_area": True},
])
def test_invalid_filler_config(kwargs):
    with pytest.raises(ValueError):
        HoleFiller(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"fill_holes": 1}, {"hole_connectivity": 6}, {"max_hole_area": -1},
])
def test_invalid_morphology_config(kwargs):
    with pytest.raises(ValueError):
        MorphologyConfig(**kwargs)


def test_processor_opt_in_and_order():
    mask = np.zeros((30, 30), np.uint8)
    mask[3:27, 3:27] = 255
    mask[9:21, 9:21] = 0
    base = MorphologicalProcessor(MorphologyConfig(kernel_size=3))
    refined = MorphologicalProcessor(MorphologyConfig(kernel_size=3, fill_holes=True))
    expected = HoleFiller().fill(base.process(mask))
    np.testing.assert_array_equal(refined.process(mask), expected)
    assert base.process(mask)[15, 15] == 0
    assert refined.process(mask)[15, 15] == 255


def test_hole_filling_only():
    mask = np.full((10, 10), 255, np.uint8)
    mask[3:7, 3:7] = 0
    config = MorphologyConfig(opening_iterations=0, closing_iterations=0, fill_holes=True)
    np.testing.assert_array_equal(MorphologicalProcessor(config).process(mask),
                                  np.full_like(mask, 255))
