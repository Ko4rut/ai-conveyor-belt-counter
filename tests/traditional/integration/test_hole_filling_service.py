import cv2
import numpy as np

from configs.traditional.morphology import MorphologyConfig
from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.segmentation.segmentation_service import SegmentationService


def test_runtime_service_fills_large_hole():
    hsv = np.zeros((50, 50, 3), np.uint8)
    hsv[:] = (0, 0, 40)
    hsv[5:45, 5:45] = (35, 200, 180)
    hsv[15:35, 15:35] = (0, 0, 40)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    segmentation = SegmentationService(
        ColorSegmentationConfig((25, 100, 80), (45, 255, 255)),
        PreprocessingConfig(blur_kernel_size=1),
    )
    config = MorphologyConfig(kernel_shape="rectangle", kernel_size=7, fill_holes=True)
    actual = MorphologyService(segmentation, config).process(frame)
    expected = np.zeros((50, 50), np.uint8)
    expected[5:45, 5:45] = 255
    np.testing.assert_array_equal(actual, expected)
