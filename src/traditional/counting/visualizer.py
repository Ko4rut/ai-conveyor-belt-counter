import cv2
import numpy as np

from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.model import TrackedObject
from src.common.counting.visualizer import CountingOverlay
from src.common.profiling import Timer


class TraditionalCountingVisualizer(CountingOverlay):
    def __init__(self, *, show_boxes: bool = True, show_ids: bool = True,
                 show_masks: bool = False, show_centroids: bool = False,
                 timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)
        self.show_boxes = show_boxes
        self.show_ids = show_ids
        self.show_masks = show_masks
        self.show_centroids = show_centroids

    @staticmethod
    def overlay_masks(output: np.ndarray, labels: np.ndarray) -> None:
        """Color all positive instance labels, including untracked detections."""
        if (not isinstance(labels, np.ndarray) or labels.dtype != np.int32
                or labels.shape != output.shape[:2] or np.any(labels < 0)):
            raise ValueError("Expected nonnegative int32 labels matching frame")
        foreground = labels > 0
        if not np.any(foreground):
            return
        # Bounded arithmetic avoids allocating a palette up to a sparse label ID.
        ids = labels[foreground].astype(np.int64) % 251
        colors = np.column_stack([
            40 + (ids * 73) % 216,
            40 + (ids * 137) % 216,
            40 + (ids * 191) % 216,
        ]).astype(np.uint8)
        output[foreground] = cv2.addWeighted(
            output[foreground].reshape(-1, 1, 3), .55,
            colors.reshape(-1, 1, 3), .45, 0
        ).reshape(-1, 3)

    def render(self, frame: np.ndarray, objects: list[TrackedObject],
               counter: TriggerZoneCounter, *, instance_labels: np.ndarray | None = None,
               centroids: dict[int, tuple[float, float]] | None = None) -> np.ndarray:
        output = frame.copy()
        if self.show_masks:
            with self.timer.measure("visualization.masks"):
                self.overlay_masks(output, instance_labels)
        h, w = output.shape[:2]
        if self.show_boxes or self.show_ids or self.show_centroids:
            for obj in objects:
                x0, y0, x1, y1 = (
                    max(0, min(w - 1, int(obj.x_min))),
                    max(0, min(h - 1, int(obj.y_min))),
                    max(0, min(w - 1, int(np.ceil(obj.x_max)) - 1)),
                    max(0, min(h - 1, int(np.ceil(obj.y_max)) - 1)),
                )
                if self.show_boxes:
                    cv2.rectangle(output, (x0, y0), (x1, y1), (0, 255, 0), 1)
                if self.show_ids:
                    cv2.putText(output, f"ID {obj.track_id}", (x0, max(10, y0)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                if self.show_centroids and centroids is not None and obj.track_id in centroids:
                    cx, cy = centroids[obj.track_id]
                    point = (max(0, min(w - 1, int(round(cx)))),
                             max(0, min(h - 1, int(round(cy)))))
                    cv2.circle(output, point, 3, (0, 0, 255), -1)
        config = counter.config
        self.draw_counting_zone(output, config.line_y, config.trigger_buffer,
                                config.belt_divider)
        self.draw_counts(output, counter.count_a, counter.count_b, counter.total)
        return output
