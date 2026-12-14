import numpy as np

from configs.traditional.morphology import MorphologyConfig
from src.common.profiling import Timer
from src.traditional.segmentation.segmentation_service import SegmentationService
from .morphological_processor import MorphologicalProcessor


class MorphologyService:
    """Compose existing segmentation with mask refinement, without fitting."""

    def __init__(self, segmentation_service: SegmentationService,
                 config: MorphologyConfig | None = None, *, timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)
        self.segmentation_service = segmentation_service
        self.processor = MorphologicalProcessor(config, timer=self.timer)

    @classmethod
    def from_baseline(cls, *, timer: Timer | None = None) -> "MorphologyService":
        """Construct the frozen foreground baseline without reading a dataset."""
        from configs.traditional.baseline import (
            BASELINE_MORPHOLOGY, BASELINE_PREPROCESSING, BASELINE_SEGMENTATION,
        )

        segmentation = SegmentationService(BASELINE_SEGMENTATION, BASELINE_PREPROCESSING, timer=timer)
        return cls(segmentation, BASELINE_MORPHOLOGY, timer=timer)

    def process(self, frame: np.ndarray) -> np.ndarray:
        with self.timer.measure("segmentation"):
            mask = self.segmentation_service.segment(frame)
        with self.timer.measure("morphology"):
            return self.processor.process(mask)
