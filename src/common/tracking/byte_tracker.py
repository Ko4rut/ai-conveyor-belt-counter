from dataclasses import asdict
from inspect import signature
from types import SimpleNamespace

import numpy as np

from configs.common.tracking import ByteTrackConfig
from src.common.counting.model import TrackedObject
from .model import TrackMatch, TrackingDetection


def _create_backend(config: ByteTrackConfig):
    # Lazy import: geometry/counter modules do not need Ultralytics.
    from ultralytics.trackers.byte_tracker import BYTETracker

    args = SimpleNamespace(tracker_type="bytetrack", **asdict(config))
    # Older versions scale the buffer by frame_rate / 30. Keep frame units.
    kwargs = {"frame_rate": 30} if "frame_rate" in signature(BYTETracker).parameters else {}
    return BYTETracker(args, **kwargs)


def _make_boxes(rows: np.ndarray, shape: tuple[int, int]):
    from ultralytics.engine.results import Boxes

    return Boxes(rows, shape)


class ByteTracker:
    """Shared stateful association, without running YOLO inference.

    Create one instance per video; call update once per consecutive frame,
    including empty detections. Do not share across concurrent videos.
    """

    def __init__(self, config: ByteTrackConfig | None = None):
        self.config = config or ByteTrackConfig()
        self._backend = _create_backend(self.config)

    def update(self, detections: list[TrackingDetection],
               frame: np.ndarray) -> list[TrackMatch]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or (
            frame.shape[2] != 3 or min(frame.shape[:2]) <= 0
            or frame.dtype != np.uint8
        ):
            raise ValueError("Expected a nonempty uint8 BGR frame")

        rows = np.asarray(
            [(*d.bbox, d.confidence, d.class_id) for d in detections],
            dtype=np.float32,
        ).reshape(-1, 6)
        height, width = frame.shape[:2]
        boxes = _make_boxes(rows, (height, width))
        output = np.asarray(self._backend.update(boxes, frame))
        if output.size == 0:
            return []
        # Ultralytics axis-aligned result: xyxy, id, score, class, source index.
        if output.ndim != 2 or output.shape[1] != 8 or not np.isfinite(output).all():
            raise RuntimeError("Unexpected ByteTrack output contract (expected N x 8)")
        matches = []
        seen_ids, seen_indices = set(), set()
        for x0, y0, x1, y1, tid, score, cls, idx in output:
            track_id, class_id, index = int(tid), int(cls), int(idx)
            if (track_id != tid or track_id <= 0 or class_id != cls or class_id < 0
                    or index != idx or not 0 <= index < len(detections)
                    or track_id in seen_ids or index in seen_indices
                    or not 0 <= score <= 1):
                raise RuntimeError("Invalid or duplicate ByteTrack association")
            seen_ids.add(track_id)
            seen_indices.add(index)
            # Match Results.update clipping and use the same geometry for both detectors.
            x0, x1 = np.clip([x0, x1], 0, width).tolist()
            y0, y1 = np.clip([y0, y1], 0, height).tolist()
            matches.append(TrackMatch(
                TrackedObject(track_id, x0, y0, x1, y1, float(score)),
                index, class_id,
            ))
        return matches
