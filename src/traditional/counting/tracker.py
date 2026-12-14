from dataclasses import dataclass

import numpy as np

from configs.common.tracking import ByteTrackConfig
from src.common.counting.model import TrackedObject
from src.common.tracking import ByteTracker
from src.traditional.instance_separation import InstanceSeparationService
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.object_detection import Detection, ObjectDetector
from .adapter import to_tracking_detections


@dataclass(frozen=True)
class TraditionalFrameResult:
    objects: list[TrackedObject]
    detections: list[Detection]
    instance_labels: np.ndarray
    centroids: dict[int, tuple[float, float]]


class TraditionalTracker:
    """Traditional detection followed by the same ByteTrack backend as YOLO."""

    def __init__(self, config: ByteTrackConfig | None = None, *,
                 foreground=None, separator=None, detector=None, tracker=None):
        self.foreground = foreground if foreground is not None else MorphologyService.from_baseline()
        self.separator = separator if separator is not None else InstanceSeparationService()
        self.detector = detector if detector is not None else ObjectDetector()
        self.tracker = tracker if tracker is not None else ByteTracker(config)

    def track(self, frame: np.ndarray) -> tuple[list[TrackedObject], list[Detection]]:
        result = self.track_frame(frame)
        return result.objects, result.detections

    def track_frame(self, frame: np.ndarray) -> TraditionalFrameResult:
        """Return masks and matched region centroids without repeating detection."""
        mask = self.foreground.process(frame)
        labels = self.separator.process(mask)
        detections = self.detector.process(labels)
        matches = self.tracker.update(to_tracking_detections(detections), frame)
        return TraditionalFrameResult(
            [m.object for m in matches], detections, labels,
            {m.object.track_id: detections[m.detection_index].centroid for m in matches},
        )
