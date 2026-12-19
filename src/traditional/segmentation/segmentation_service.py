import numpy as np

from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig
from src.traditional.preprocessing import ImagePreprocessor
from src.common.profiling import Timer
from .color_segmentor import ColorSegmentor
from .calibration_service import CalibrationResult


class SegmentationService:
    """Runtime preprocessing + HSV segmentation; no dataset or fitting."""

    def __init__(self, config: ColorSegmentationConfig,
                 preprocessing_config: PreprocessingConfig, *, timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)
        self.preprocessor = ImagePreprocessor(preprocessing_config, timer=self.timer)
        self.segmentor = ColorSegmentor(config)

    @classmethod
    def from_calibration(cls, result: CalibrationResult) -> "SegmentationService":
        return cls(result.config, result.preprocessing_config)

    def segment(self, frame: np.ndarray) -> np.ndarray:
        with self.timer.measure("preprocessing"):
            hsv = self.preprocessor.process(frame).hsv
        with self.timer.measure("segmentation.hsv_threshold"):
            return self.segmentor.segment(hsv)
