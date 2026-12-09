import numpy as np

from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig
from src.traditional.preprocessing import ImagePreprocessor
from .color_segmentor import ColorSegmentor
from .calibration_service import CalibrationResult


class SegmentationService:
    """Runtime preprocessing + HSV segmentation; no dataset or fitting."""

    def __init__(self, config: ColorSegmentationConfig,
                 preprocessing_config: PreprocessingConfig):
        self.preprocessor = ImagePreprocessor(preprocessing_config)
        self.segmentor = ColorSegmentor(config)

    @classmethod
    def from_calibration(cls, result: CalibrationResult) -> "SegmentationService":
        return cls(result.config, result.preprocessing_config)

    def segment(self, frame: np.ndarray) -> np.ndarray:
        return self.segmentor.segment(self.preprocessor.process(frame).hsv)
