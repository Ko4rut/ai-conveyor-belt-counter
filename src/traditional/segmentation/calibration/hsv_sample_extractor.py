import numpy as np

from configs.traditional.segmentation import HSVCalibrationConfig


class HSVSampleExtractor:
    """Extract uniformly sampled foreground pixels from the union mask."""

    def __init__(self, config: HSVCalibrationConfig):
        self.config = config
        self._rng = np.random.default_rng(config.seed)

    def extract(self, hsv: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if (not isinstance(hsv, np.ndarray) or hsv.size == 0
                or hsv.ndim != 3 or hsv.shape[2] != 3 or hsv.dtype != np.uint8):
            raise ValueError("Expected a nonempty uint8 HSV image")
        if (not isinstance(mask, np.ndarray) or mask.shape != hsv.shape[:2]
                or mask.dtype != np.uint8 or not np.all((mask == 0) | (mask == 255))):
            raise ValueError("Expected a matching uint8 binary mask")
        indices = np.flatnonzero(mask)
        if len(indices) > self.config.max_pixels_per_image:
            indices = self._rng.choice(
                indices, self.config.max_pixels_per_image, replace=False
            )
        return hsv.reshape(-1, 3)[indices]
