import numpy as np
from skimage.measure import regionprops

from .detection import Detection
from src.common.profiling import Timer


class ObjectDetector:
    """Extract regions directly from bounded Watershed labels; no compaction."""

    # scipy.ndimage.find_objects allocates by maximum label, not instance count.
    MAX_LABEL_ID = 1_000_000

    def __init__(self, *, timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)

    def process(self, instance_label_map: np.ndarray) -> list[Detection]:
        with self.timer.measure("detection.validate"):
            if (not isinstance(instance_label_map, np.ndarray)
                    or instance_label_map.ndim != 2 or instance_label_map.size == 0
                    or instance_label_map.dtype != np.int32):
                raise ValueError("Expected a nonempty 2D int32 instance label map")
            if np.any(instance_label_map < 0):
                raise ValueError("Instance labels must be nonnegative")
            if int(instance_label_map.max()) > self.MAX_LABEL_ID:
                raise ValueError(f"Instance label ID exceeds safe limit {self.MAX_LABEL_ID}")
        with self.timer.measure("detection.region_properties"):
            detections = []
            for region in regionprops(instance_label_map):
                y0, x0, y1, x1 = region.bbox
                cy, cx = region.centroid
                detections.append(Detection(
                    label_id=int(region.label),
                    bbox=(int(x0), int(y0), int(x1), int(y1)),
                    centroid=(float(cx), float(cy)),
                    area=int(region.area),
                ))
        return detections
