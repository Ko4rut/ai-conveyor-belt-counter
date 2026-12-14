from src.common.tracking import TrackingDetection
from src.traditional.object_detection import Detection


def to_tracking_detections(detections: list[Detection]) -> list[TrackingDetection]:
    """Traditional CV has no confidence; 1.0 is a compatibility convention."""
    return [TrackingDetection(tuple(float(v) for v in d.bbox), 1.0, 0)
            for d in detections]
