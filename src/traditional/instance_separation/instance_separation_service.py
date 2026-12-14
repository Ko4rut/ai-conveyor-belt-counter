import numpy as np

from src.common.profiling import Timer

from .distance_transform import DistanceTransform
from .marker_extractor import MarkerExtractor
from .watershed_segmentor import WatershedSegmentor


class InstanceSeparationService:
    """Compose distance, marker and watershed stages on a refined mask."""

    def __init__(self, distance_transform: DistanceTransform | None = None,
                 marker_extractor: MarkerExtractor | None = None,
                 watershed_segmentor: WatershedSegmentor | None = None, *, timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)
        self.distance_transform = distance_transform or DistanceTransform()
        self.marker_extractor = marker_extractor or MarkerExtractor()
        self.watershed_segmentor = watershed_segmentor or WatershedSegmentor()

    def process(self, refined_mask: np.ndarray) -> np.ndarray:
        with self.timer.measure("separation.distance_transform"):
            distance = self.distance_transform.process(refined_mask)
        with self.timer.measure("separation.marker_extraction"):
            markers = self.marker_extractor.process(distance)
        with self.timer.measure("separation.watershed"):
            return self.watershed_segmentor.process(refined_mask, distance, markers)
