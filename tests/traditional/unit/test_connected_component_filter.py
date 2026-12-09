import numpy as np
import pytest

from src.traditional.morphology.connected_component_filter import ConnectedComponentFilter


def test_removes_only_small_components():
    mask = np.zeros((30, 40), np.uint8)
    mask[2:12, 2:12] = 255
    mask[5, 5] = 0  # a hole must not be filled by area filtering
    mask[15:17, 15:17] = 255  # exact threshold
    mask[25, 25] = 255
    original = mask.copy()
    expected = mask.copy()
    expected[25, 25] = 0
    output = ConnectedComponentFilter(4).filter(mask)
    np.testing.assert_array_equal(output, expected)
    np.testing.assert_array_equal(mask, original)
    assert output.dtype == np.uint8 and not np.shares_memory(mask, output)


def test_diagonal_connectivity():
    mask = np.zeros((5, 5), np.uint8)
    mask[1, 1] = mask[2, 2] = 255
    assert not ConnectedComponentFilter(2, 4).filter(mask).any()
    np.testing.assert_array_equal(ConnectedComponentFilter(2, 8).filter(mask), mask)


@pytest.mark.parametrize("value", [0, 255])
def test_uniform_mask(value):
    mask = np.full((5, 5), value, np.uint8)
    np.testing.assert_array_equal(ConnectedComponentFilter(1).filter(mask), mask)


@pytest.mark.parametrize("kwargs", [dict(min_area=0), dict(min_area=True),
    dict(min_area=1.5), dict(min_area=1, connectivity=6)])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ConnectedComponentFilter(**kwargs)


@pytest.mark.parametrize("mask", [None, np.zeros((0, 0), np.uint8),
    np.zeros((3, 3, 3), np.uint8), np.zeros((3, 3), float),
    np.full((3, 3), 1, np.uint8)])
def test_invalid_mask(mask):
    with pytest.raises(ValueError):
        ConnectedComponentFilter(2).filter(mask)


def test_attached_noise_is_not_removed():
    mask = np.zeros((12, 12), np.uint8)
    mask[2:8, 2:8] = 255
    mask[5, 8:11] = 255
    np.testing.assert_array_equal(ConnectedComponentFilter(4).filter(mask), mask)
