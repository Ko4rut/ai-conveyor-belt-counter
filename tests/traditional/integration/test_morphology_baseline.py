import cv2
import numpy as np
import pytest

from configs.traditional.baseline import (
    BASELINE_MORPHOLOGY, BASELINE_PREPROCESSING, BASELINE_SEGMENTATION,
)
from configs.traditional.morphology import MorphologyConfig
from src.traditional.morphology import (
    ConnectedComponentFilter, HoleFiller, MorphologicalProcessor,
)
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.segmentation.segmentation_service import SegmentationService


@pytest.mark.parametrize("kwargs", [
    {"min_component_area": 0},
    {"min_component_area": True},
    {"min_component_area": 2.5},
    {"component_connectivity": 6},
    {"component_connectivity": 8.0},
])
def test_invalid_area_config(kwargs):
    with pytest.raises(ValueError):
        MorphologyConfig(**kwargs)


def test_area_filter_is_opt_in_and_runs_before_hole_filling():
    mask = np.zeros((40, 60), np.uint8)
    mask[3:30, 3:30] = 255
    mask[10:20, 10:20] = 0
    mask[3:13, 40:50] = 255
    mask[4:12, 41:49] = 0  # ring has area 36, filled square would have area 100
    mask[35, 35] = 255
    original = mask.copy()
    disabled = MorphologicalProcessor(MorphologyConfig(
        opening_iterations=0, closing_iterations=0, fill_holes=True,
    )).process(mask)
    assert disabled[8, 45] == 255 and disabled[35, 35] == 255
    enabled = MorphologicalProcessor(MorphologyConfig(
        opening_iterations=0, closing_iterations=0, fill_holes=True,
        min_component_area=50,
    )).process(mask)
    expected = np.zeros_like(mask)
    expected[3:30, 3:30] = 255
    np.testing.assert_array_equal(enabled, expected)
    np.testing.assert_array_equal(mask, original)


def test_frozen_baseline_matches_explicit_steps():
    hsv = np.zeros((150, 190, 3), np.uint8)
    hsv[:] = (0, 0, 40)
    hsv[15:115, 15:115] = (55, 200, 180)
    hsv[45:75, 45:75] = (0, 0, 40)
    hsv[20:40, 140:160] = (55, 200, 180)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    original = frame.copy()
    service = MorphologyService.from_baseline()
    raw = SegmentationService(BASELINE_SEGMENTATION, BASELINE_PREPROCESSING).segment(frame)
    assert raw[60, 60] == 0 and raw[30, 150] == 255
    opening = MorphologicalProcessor(BASELINE_MORPHOLOGY).opening(raw)
    filtered = ConnectedComponentFilter(898, 8).filter(opening)
    expected = HoleFiller(8).fill(filtered)
    actual = service.process(frame)
    np.testing.assert_array_equal(actual, expected)
    assert actual[60, 60] == 255 and actual[30, 150] == 0
    assert actual.shape == frame.shape[:2] and actual.dtype == np.uint8
    np.testing.assert_array_equal(frame, original)


def test_legacy_defaults_do_not_enable_area_filter():
    assert MorphologyConfig().min_component_area is None
    mask = np.zeros((30, 30), np.uint8)
    mask[5:10, 5:10] = 255
    config = MorphologyConfig(opening_iterations=0, closing_iterations=0)
    result = MorphologicalProcessor(config).process(mask)
    np.testing.assert_array_equal(result, mask)
    assert not np.shares_memory(result, mask)
