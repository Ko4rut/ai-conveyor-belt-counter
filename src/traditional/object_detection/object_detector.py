import numpy as np
from skimage.measure import regionprops

from .detection import Detection


class ObjectDetector:
    """Extract one detection per positive label, without filtering or relabeling."""

    def process(self, instance_label_map: np.ndarray) -> list[Detection]:
        if (not isinstance(instance_label_map, np.ndarray)
                or instance_label_map.ndim != 2 or instance_label_map.size == 0
                or instance_label_map.dtype != np.int32):
            raise ValueError("Expected a nonempty 2D int32 instance label map")
        if np.any(instance_label_map < 0):
            raise ValueError("Instance labels must be nonnegative")
        # Compact sparse IDs before regionprops to avoid allocations up to max ID.
        ids, inverse = np.unique(instance_label_map, return_inverse=True)
        offset = int(ids[0] != 0)
        compact = (inverse.reshape(instance_label_map.shape) + offset).astype(np.int32)
        detections = []
        for region in regionprops(compact):
            y0, x0, y1, x1 = region.bbox
            cy, cx = region.centroid
            detections.append(Detection(
                label_id=int(ids[region.label - offset]),
                bbox=(int(x0), int(y0), int(x1), int(y1)),
                centroid=(float(cx), float(cy)),
                area=int(region.area),
            ))
        return detections
