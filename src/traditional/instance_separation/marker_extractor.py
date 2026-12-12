import cv2
import numpy as np

from configs.traditional.instance_separation import MarkerExtractionConfig


class MarkerExtractor:
    """Label positive local-maximum regions in a float32 distance map.

    Zero means no seed; positive int32 labels identify connected seed regions.
    All peaks are retained, including possible false peaks. No random selection.
    """

    def __init__(self, config: MarkerExtractionConfig | None = None):
        self.config = config or MarkerExtractionConfig()
        size = self.config.neighborhood_size
        self._kernel = np.ones((size, size), dtype=np.uint8)

    @staticmethod
    def validate_distance_map(distance_map: np.ndarray) -> None:
        if (not isinstance(distance_map, np.ndarray) or distance_map.ndim != 2
                or distance_map.size == 0 or distance_map.dtype != np.float32):
            raise ValueError("Expected a nonempty 2D float32 distance map")
        if not np.isfinite(distance_map).all() or np.any(distance_map < 0):
            raise ValueError("Distances must be finite and nonnegative")

    def process(self, distance_map: np.ndarray) -> np.ndarray:
        self.validate_distance_map(distance_map)
        local_max = cv2.dilate(distance_map, self._kernel)
        peaks = ((distance_map == local_max) & (distance_map > 0)).astype(np.uint8)
        _, labels = cv2.connectedComponents(peaks, connectivity=self.config.connectivity)
        return labels
