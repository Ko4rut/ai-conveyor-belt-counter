import numpy as np

from configs.traditional.morphology import MorphologyConfig
from src.traditional.segmentation.segmentation_service import SegmentationService
from .morphological_processor import MorphologicalProcessor


class MorphologyService:
    """Compose existing segmentation with mask refinement, without fitting."""

    def __init__(self, segmentation_service: SegmentationService,
                 config: MorphologyConfig | None = None):
        self.segmentation_service = segmentation_service
        self.processor = MorphologicalProcessor(config)

    def process(self, frame: np.ndarray) -> np.ndarray:
        mask = self.segmentation_service.segment(frame)
        return self.processor.process(mask)
