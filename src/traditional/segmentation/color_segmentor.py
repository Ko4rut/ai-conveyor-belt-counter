import cv2
import numpy as np

from configs.traditional.segmentation import ColorSegmentationConfig
from .segmentor import Segmentor


class ColorSegmentor(Segmentor):
    """Threshold a preprocessed uint8 OpenCV HSV image."""

    def __init__(self, config: ColorSegmentationConfig):
        self.config = config
        self.lower_bound = np.array(config.lower_bound, dtype=np.uint8)
        self.upper_bound = np.array(config.upper_bound, dtype=np.uint8)

    def segment(self, image: np.ndarray) -> np.ndarray:
        if (not isinstance(image, np.ndarray) or image.size == 0
                or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8):
            raise ValueError("Expected a nonempty uint8 HSV image (H, W, 3)")
        return cv2.inRange(image, self.lower_bound, self.upper_bound)
