import cv2
import numpy as np

from configs.traditional.morphology import MorphologyConfig
from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.segmentation.segmentation_service import SegmentationService


def test_segmentation_then_morphology():
    hsv = np.zeros((21, 21, 3), dtype=np.uint8)
    hsv[:] = (0, 0, 40)
    hsv[5:16, 5:16] = (35, 200, 180)
    hsv[10, 10] = (0, 0, 40)
    hsv[2, 2] = (35, 200, 180)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    original = frame.copy()
    segmentation = SegmentationService(
        ColorSegmentationConfig((25, 100, 80), (45, 255, 255)),
        PreprocessingConfig(blur_kernel_size=1),
    )
    raw = segmentation.segment(frame)
    assert raw[2, 2] == 255 and raw[10, 10] == 0
    service = MorphologyService(segmentation, MorphologyConfig(kernel_shape="rectangle"))
    refined = service.process(frame)
    expected = np.zeros((21, 21), np.uint8)
    expected[5:16, 5:16] = 255
    np.testing.assert_array_equal(refined, expected)
    np.testing.assert_array_equal(frame, original)
