import numpy as np

from configs.common.tracking import ByteTrackConfig
from src.common.counting.model import TrackedObject
from src.common.tracking import ByteTracker
from src.traditional.instance_separation import InstanceSeparationService
from src.traditional.morphology.morphology_service import MorphologyService
from src.traditional.object_detection import Detection, ObjectDetector
from .adapter import to_tracking_detections


class TraditionalTracker:
    """Traditional detection followed by the same ByteTrack backend as YOLO."""

    def __init__(self, config: ByteTrackConfig | None = None, *,
                 foreground=None, separator=None, detector=None, tracker=None):
        self.foreground = foreground if foreground is not None else MorphologyService.from_baseline()
        self.separator = separator if separator is not None else InstanceSeparationService()
        self.detector = detector if detector is not None else ObjectDetector()
        self.tracker = tracker if tracker is not None else ByteTracker(config)

    def track(self, frame: np.ndarray) -> tuple[list[TrackedObject], list[Detection]]:
        mask = self.foreground.process(frame)
        labels = self.separator.process(mask)
        detections = self.detector.process(labels)
        matches = self.tracker.update(to_tracking_detections(detections), frame)
        return [m.object for m in matches], detections
