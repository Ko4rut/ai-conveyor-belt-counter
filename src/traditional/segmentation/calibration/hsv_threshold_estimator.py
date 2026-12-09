import numpy as np

from configs.traditional.segmentation import ColorSegmentationConfig, HSVCalibrationConfig


class HSVThresholdEstimator:
    """Estimate one inclusive HSV box using marginal foreground percentiles."""

    def __init__(self, config: HSVCalibrationConfig):
        self.config = config

    def estimate(self, pixels: np.ndarray) -> ColorSegmentationConfig:
        if (not isinstance(pixels, np.ndarray) or pixels.ndim != 2
                or pixels.shape[1] != 3 or len(pixels) == 0
                or pixels.dtype != np.uint8 or np.any(pixels[:, 0] > 179)):
            raise ValueError("Expected nonempty uint8 HSV samples (N, 3)")
        low, high = np.percentile(
            pixels, [self.config.lower_percentile, self.config.upper_percentile], axis=0
        )
        return ColorSegmentationConfig(
            lower_bound=tuple(int(value) for value in np.floor(low)),
            upper_bound=tuple(int(value) for value in np.ceil(high)),
        )
