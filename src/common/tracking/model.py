from dataclasses import dataclass
import math

from src.common.counting.model import TrackedObject


@dataclass(frozen=True)
class TrackingDetection:
    """Detector-independent observation; XYXY in original frame pixels."""

    bbox: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0

    def __post_init__(self) -> None:
        if len(self.bbox) != 4 or not all(math.isfinite(v) for v in self.bbox):
            raise ValueError("Expected four finite XYXY coordinates")
        x0, y0, x1, y1 = self.bbox
        if x1 <= x0 or y1 <= y0:
            raise ValueError("Bounding box must have positive width and height")
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Confidence must be in [0, 1]")
        if type(self.class_id) is not int or self.class_id < 0:
            raise ValueError("class_id must be a nonnegative integer")


@dataclass(frozen=True)
class TrackMatch:
    """A confirmed current-frame track and its source detection index."""

    object: TrackedObject
    detection_index: int
    class_id: int
