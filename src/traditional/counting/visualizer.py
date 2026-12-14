import cv2
import numpy as np

from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.model import TrackedObject
from src.common.counting.visualizer import CountingOverlay


class TraditionalCountingVisualizer(CountingOverlay):
    def render(self, frame: np.ndarray, objects: list[TrackedObject],
               counter: TriggerZoneCounter) -> np.ndarray:
        output = frame.copy()
        h, w = output.shape[:2]
        for obj in objects:
            x0, y0, x1, y1 = (
                max(0, min(w - 1, int(obj.x_min))),
                max(0, min(h - 1, int(obj.y_min))),
                max(0, min(w - 1, int(np.ceil(obj.x_max)) - 1)),
                max(0, min(h - 1, int(np.ceil(obj.y_max)) - 1)),
            )
            cv2.rectangle(output, (x0, y0), (x1, y1), (0, 255, 0), 1)
            cv2.putText(output, f"ID {obj.track_id}", (x0, max(10, y0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        config = counter.config
        self.draw_counting_zone(output, config.line_y, config.trigger_buffer,
                                config.belt_divider)
        self.draw_counts(output, counter.count_a, counter.count_b, counter.total)
        return output
