from dataclasses import dataclass
from pathlib import Path

import numpy as np

from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig, HSVCalibrationConfig
from src.traditional.preprocessing import ImagePreprocessor
from .calibration.dataset import load_samples, read_annotated_image
from .calibration import HSVSampleExtractor, HSVThresholdEstimator


@dataclass(frozen=True)
class CalibrationResult:
    config: ColorSegmentationConfig
    preprocessing_config: PreprocessingConfig
    pixels: np.ndarray
    image_count: int


class CalibrationService:
    """Fit HSV bounds offline; the public fit method has no split argument."""

    def __init__(
        self,
        preprocessing_config: PreprocessingConfig | None = None,
        calibration_config: HSVCalibrationConfig | None = None,
    ):
        self.preprocessing_config = preprocessing_config or PreprocessingConfig()
        self.calibration_config = calibration_config or HSVCalibrationConfig()

    def fit(self, dataset_root: Path) -> CalibrationResult:
        samples = load_samples(dataset_root, "train")
        preprocessor = ImagePreprocessor(self.preprocessing_config)
        extractor = HSVSampleExtractor(self.calibration_config)
        collected = []
        for sample in samples:
            frame, mask = read_annotated_image(sample)
            hsv = preprocessor.process(frame).hsv
            pixels = extractor.extract(hsv, mask)
            if len(pixels):
                collected.append(pixels)
        if not collected:
            raise ValueError("No foreground pixels in training dataset")
        pixels = np.concatenate(collected, axis=0)
        config = HSVThresholdEstimator(self.calibration_config).estimate(pixels)
        return CalibrationResult(config, self.preprocessing_config, pixels, len(samples))
