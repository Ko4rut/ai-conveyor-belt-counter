import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Results

from configs.common.tracking import ByteTrackConfig
from src.common.counting.model import TrackedObject
from src.common.tracking import ByteTracker, TrackingDetection


class ObjectTracker:
    """YOLO inference adapter for the shared ByteTrack backend."""

    def __init__(self, model: YOLO, imgsz: int = 640, conf: float = 0.3,
                 iou: float = 0.7, device: str | int = "cpu",
                 tracking_config: ByteTrackConfig | None = None, *, tracker=None):
        self.model = model
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device
        self.tracking_config = tracking_config
        self._tracker = tracker

    def track(self, frame: np.ndarray) -> tuple[list[TrackedObject], Results]:
        if self._tracker is None:
            self._tracker = ByteTracker(self.tracking_config)
        result = self.model.predict(
            source=frame, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
            device=self.device, verbose=False,
        )[0]
        boxes = result.boxes
        detections = []
        if boxes is not None:
            for box, score, cls in zip(boxes.xyxy.cpu().tolist(),
                                       boxes.conf.cpu().tolist(),
                                       boxes.cls.int().cpu().tolist(), strict=True):
                detections.append(TrackingDetection(tuple(box), score, cls))
        matches = self._tracker.update(detections, frame)
        if not matches:
            # Same no-match behavior as Ultralytics tracking callback.
            return [], result

        # Keep original segmentation masks aligned with their source detections.
        indices = np.asarray([m.detection_index for m in matches], dtype=np.int64)
        tracked = result[indices]
        rows = []
        for match in matches:
            obj = match.object
            rows.append([obj.x_min, obj.y_min, obj.x_max, obj.y_max,
                         obj.track_id, obj.confidence, match.class_id])
        tracked.update(boxes=torch.as_tensor(rows, dtype=torch.float32,
                                            device=boxes.data.device))
        return [m.object for m in matches], tracked

    def extract_objects(self, result: Results) -> list[TrackedObject]:
        """Compatibility helper for already tracked Ultralytics Results."""
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [
            TrackedObject(track_id, *box, confidence)
            for box, track_id, confidence in zip(
                boxes.xyxy.cpu().tolist(), boxes.id.int().cpu().tolist(),
                boxes.conf.cpu().tolist(), strict=True
            )
        ]
