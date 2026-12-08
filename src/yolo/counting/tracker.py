import numpy as np
from ultralytics import YOLO
from ultralytics.engine.results import Results

from src.common.counting.model import TrackedObject


class ObjectTracker:
    """Theo dõi đối tượng qua các frame bằng YOLO và ByteTrack."""

    def __init__(
        self,
        model: YOLO,
        imgsz: int = 640,
        conf: float = 0.3,
        iou: float = 0.7,
        device: str | int = "cpu"
    ):
        self.model = model
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = device

    def track(
        self,
        frame: np.ndarray
    ) -> tuple[list[TrackedObject], Results]:

        result = self.model.track(
            source=frame,
            persist=True,
            tracker="bytetrack.yaml",
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False
        )[0]

        objects = self.extract_objects(result)

        return objects, result

    def extract_objects(
        self,
        result: Results
    ) -> list[TrackedObject]:

        boxes = result.boxes

        # Không có đối tượng hoặc chưa được gán Track ID.
        if boxes is None or boxes.id is None:
            return []

        coordinates = boxes.xyxy.cpu().tolist()
        track_ids = boxes.id.int().cpu().tolist()
        confidences = boxes.conf.cpu().tolist()

        objects = []

        for box, track_id, confidence in zip(
            coordinates,
            track_ids,
            confidences,
            strict=True
        ):
            obj = TrackedObject(
                track_id=track_id,
                x_min=box[0],
                y_min=box[1],
                x_max=box[2],
                y_max=box[3],
                confidence=confidence
            )

            objects.append(obj)

        return objects