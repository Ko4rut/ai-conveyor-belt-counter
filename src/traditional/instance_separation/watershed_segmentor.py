import cv2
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
        if self.config.method == "component-crop":
            return self._component_crop(refined_mask, distance_map, markers)
        return self._flood(distance_map, markers, foreground)

    def _flood(self, distance_map, markers, foreground):
        return watershed(-distance_map, markers=markers, mask=foreground,
                         connectivity=1 if self.config.connectivity == 4 else 2,
                         watershed_line=False).astype(np.int32, copy=False)

    def _component_crop(self, mask, distance_map, markers):
        """Flood each isolated component; keep original global marker IDs.

        A single distinct seed ID can fill its entire connected component.
        For multiple IDs, use the identical watershed and original distances.
        Cropping can change tie-breaking on plateaus, so equivalence must
        be verified empirically before adopting this experimental backend.
        """
        count, components, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=self.config.connectivity)
        labels = np.zeros(mask.shape, dtype=np.int32)
        for component_id in range(1, count):
            x, y, w, h, _ = map(int, stats[component_id])
            roi = np.s_[y:y+h, x:x+w]
            region = components[roi] == component_id
            seeds = markers[roi][region]
            positive = seeds[seeds > 0]
            if not positive.size:
                continue
            out = labels[roi]
            first = int(positive[0])
            if np.all(positive == first):
                out[region] = first
                continue
            # Other components may lie inside this bounding box.
            local_markers = np.where(region, markers[roi], 0).astype(np.int32, copy=False)
            local_labels = self._flood(distance_map[roi], local_markers, region)
            out[region] = local_labels[region]
        return labels
