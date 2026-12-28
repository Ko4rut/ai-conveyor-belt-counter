import cv2
import numpy as np
import pytest

from configs.traditional.instance_separation import WatershedConfig
from src.traditional.instance_separation import (
    DistanceTransform, MarkerExtractor, WatershedSegmentor,
    InstanceSeparationService,
)


def touching_mask():
    mask = np.zeros((81, 121), np.uint8)
    cv2.circle(mask, (36, 40), 23, 255, -1)
    cv2.circle(mask, (78, 40), 23, 255, -1)
    return mask


@pytest.mark.parametrize("connectivity", [0, 6, True, 8.0])
def test_invalid_config(connectivity):
    with pytest.raises(ValueError):
        WatershedConfig(connectivity)


def test_two_touching_circles_split_and_service_matches():
    mask = touching_mask()
    distance = DistanceTransform().process(mask)
    markers = MarkerExtractor().process(distance)
    assert cv2.connectedComponents(mask)[0] == 2
    assert markers.max() == 2
    originals = [x.copy() for x in (mask, distance, markers)]
    labels = WatershedSegmentor().process(mask, distance, markers)
    assert labels.dtype == np.int32 and labels.shape == mask.shape
    assert set(np.unique(labels)) == {0, 1, 2}
    np.testing.assert_array_equal(labels > 0, mask > 0)
    np.testing.assert_array_equal(labels[markers > 0], markers[markers > 0])
    np.testing.assert_array_equal(labels, InstanceSeparationService().process(mask))
    for actual, original in zip((mask, distance, markers), originals):
        np.testing.assert_array_equal(actual, original)


def test_empty_mask_and_missing_markers():
    for mask in (np.zeros((7, 7), np.uint8), np.full((7, 7), 255, np.uint8)):
        distance = DistanceTransform().process(mask)
        markers = np.zeros(mask.shape, np.int32)
        assert not WatershedSegmentor().process(mask, distance, markers).any()


def test_unseeded_component_stays_zero_and_sparse_id_preserved():
    mask = np.zeros((10, 12), np.uint8)
    mask[1:4, 1:4] = 255
    mask[6:9, 8:11] = 255
    markers = np.zeros(mask.shape, np.int32)
    markers[2, 2] = 17
    labels = WatershedSegmentor().process(mask, DistanceTransform().process(mask), markers)
    expected = np.zeros_like(markers)
    expected[1:4, 1:4] = 17
    np.testing.assert_array_equal(labels, expected)


def test_connectivity_controls_diagonal_flooding():
    mask = np.eye(3, dtype=np.uint8) * 255
    distance = DistanceTransform().process(mask)
    markers = np.zeros((3, 3), np.int32)
    markers[0, 0] = 1
    assert np.count_nonzero(WatershedSegmentor(WatershedConfig(4)).process(mask, distance, markers)) == 1
    assert np.count_nonzero(WatershedSegmentor().process(mask, distance, markers)) == 3


@pytest.mark.parametrize("case", ["shape", "dtype", "negative", "outside", "distance_shape", "distance_support"])
def test_invalid_inputs(case):
    mask = np.zeros((5, 5), np.uint8)
    mask[1:4, 1:4] = 255
    distance = DistanceTransform().process(mask)
    markers = np.zeros(mask.shape, np.int32)
    markers[2, 2] = 1
    if case == "shape":
        markers = markers[:-1]
    elif case == "dtype":
        markers = markers.astype(np.int64)
    elif case == "negative":
        markers[2, 2] = -1
    elif case == "outside":
        markers[0, 0] = 1
    elif case == "distance_shape":
        distance = distance[:-1]
    elif case == "distance_support":
        distance[0, 0] = 1
    with pytest.raises(ValueError):
        WatershedSegmentor().process(mask, distance, markers)


def test_full_foreground_with_one_seed():
    mask = np.full((5, 7), 255, np.uint8)
    labels = InstanceSeparationService().process(mask)
    np.testing.assert_array_equal(labels, np.ones(mask.shape, np.int32))



@pytest.mark.parametrize("method", ["full-frame", "component-crop"])
@pytest.mark.parametrize("connectivity", [4, 8])
def test_watershed_backends_nested_boxes_sparse_seeds(method, connectivity):
    mask = np.zeros((12, 12), np.uint8)
    mask[1:11, 1] = mask[1:11, 10] = 255
    mask[1, 1:11] = mask[10, 1:11] = 255
    mask[4:6, 4:6] = 255
    mask[7:9, 7:9] = 255  # unseeded component inside the ring's box
    distance = DistanceTransform().process(mask)
    markers = np.zeros(mask.shape, np.int32)
    markers[1, 1] = markers[10, 10] = 37
    markers[4, 4] = 91
    expected = np.zeros_like(markers)
    expected[1:11, 1] = expected[1:11, 10] = 37
    expected[1, 1:11] = expected[10, 1:11] = 37
    expected[4:6, 4:6] = 91
    originals = [a.copy() for a in (mask, distance, markers)]
    actual = WatershedSegmentor(WatershedConfig(connectivity, method)).process(
        mask, distance, markers)
    np.testing.assert_array_equal(actual, expected)
    for a, original in zip((mask, distance, markers), originals):
        np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("connectivity,expected_pixels", [(4, 1), (8, 3)])
def test_crop_connectivity(connectivity, expected_pixels):
    mask = np.eye(3, dtype=np.uint8) * 255
    markers = np.zeros(mask.shape, np.int32)
    markers[0, 0] = 17
    labels = WatershedSegmentor(WatershedConfig(connectivity, "component-crop")).process(
        mask, DistanceTransform().process(mask), markers)
    assert np.count_nonzero(labels) == expected_pixels


def test_crop_touching_objects_preserves_seed_and_partition():
    mask = touching_mask()
    distance = DistanceTransform().process(mask)
    markers = MarkerExtractor().process(distance)
    full = WatershedSegmentor().process(mask, distance, markers)
    crop = WatershedSegmentor(WatershedConfig(method="component-crop")).process(
        mask, distance, markers)
    np.testing.assert_array_equal(crop, full)
    np.testing.assert_array_equal(crop[markers > 0], markers[markers > 0])
    np.testing.assert_array_equal(crop > 0, mask > 0)


def test_crop_no_markers_and_invalid_method():
    mask = np.full((4, 5), 255, np.uint8)
    labels = WatershedSegmentor(WatershedConfig(method="component-crop")).process(
        mask, DistanceTransform().process(mask), np.zeros(mask.shape, np.int32))
    assert not labels.any()
    with pytest.raises(ValueError):
        WatershedConfig(method="unknown")


@pytest.mark.parametrize("connectivity", [4, 8])
def test_crop_plateaus_preserve_coverage_and_seed_ids(connectivity):
    # Flat distances stress ties; exact pixel assignment between competing IDs
    # is deliberately not promised across backend implementations.
    rng = np.random.default_rng(15)
    for _ in range(10):
        mask = (rng.random((30, 40)) > .55).astype(np.uint8) * 255
        distance = (mask > 0).astype(np.float32)
        markers = np.zeros(mask.shape, np.int32)
        chosen = rng.choice(np.flatnonzero(mask), 25, replace=False)
        markers.flat[chosen] = np.arange(1, 26)
        full = WatershedSegmentor(WatershedConfig(connectivity)).process(mask, distance, markers)
        crop = WatershedSegmentor(WatershedConfig(connectivity, "component-crop")).process(
            mask, distance, markers)
        np.testing.assert_array_equal(full > 0, crop > 0)
        np.testing.assert_array_equal(crop[markers > 0], markers[markers > 0])
        assert set(np.unique(crop)) <= set(np.unique(markers))
