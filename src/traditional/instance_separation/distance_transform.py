import cv2
import numpy as np

from configs.traditional.instance_separation import DistanceTransformConfig


class DistanceTransform:
    """Convert a binary foreground mask into distances in pixel units.

    Outside the image is treated as background. Output has the original
    shape, float32 dtype and zero values on background. Input is unchanged.
    """

    def __init__(self, config: DistanceTransformConfig | None = None):
        self.config = config or DistanceTransformConfig()

    @staticmethod
    def validate_mask(mask: np.ndarray) -> None:
        if (not isinstance(mask, np.ndarray) or mask.ndim != 2
                or mask.size == 0 or mask.dtype != np.uint8):
            raise ValueError("Expected a nonempty 2D uint8 mask")
        if np.any((mask != 0) & (mask != 255)):
            raise ValueError("Binary mask must contain only 0 and 255")

    def process(self, mask: np.ndarray) -> np.ndarray:
        self.validate_mask(mask)
        padded = cv2.copyMakeBorder(
            mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
        )
        distances = cv2.distanceTransform(
            padded, cv2.DIST_L2, self.config.mask_size
        )
        return distances[1:-1, 1:-1].copy()
