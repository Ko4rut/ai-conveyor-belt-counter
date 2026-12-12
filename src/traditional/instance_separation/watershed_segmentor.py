import numpy as np
from skimage.segmentation import watershed

from configs.traditional.instance_separation import WatershedConfig
from .distance_transform import DistanceTransform
from .marker_extractor import MarkerExtractor


class WatershedSegmentor:
    """Flood negative distances from existing markers inside the foreground.

    Positive int32 IDs are preserved. Zero denotes background or an unseeded
    component. No watershed lines, marker pruning or input mutation.
    """

    def __init__(self, config: WatershedConfig | None = None):
        self.config = config or WatershedConfig()

    def process(self, refined_mask: np.ndarray, distance_map: np.ndarray,
                markers: np.ndarray) -> np.ndarray:
        DistanceTransform.validate_mask(refined_mask)
        MarkerExtractor.validate_distance_map(distance_map)
        if (not isinstance(markers, np.ndarray) or markers.dtype != np.int32
                or markers.shape != refined_mask.shape):
            raise ValueError("Expected int32 markers matching mask shape")
        if distance_map.shape != refined_mask.shape:
            raise ValueError("Distance map must match mask shape")
        foreground = refined_mask > 0
        if np.any((distance_map > 0) != foreground):
            raise ValueError("Positive distances must match foreground")
        if np.any(markers < 0) or np.any(markers[~foreground] != 0):
            raise ValueError("Markers must be nonnegative and inside foreground")
        if not np.any(markers):
            return np.zeros(refined_mask.shape, dtype=np.int32)
        return watershed(-distance_map, markers=markers, mask=foreground,
                         connectivity=1 if self.config.connectivity == 4 else 2,
                         watershed_line=False).astype(np.int32, copy=False)
