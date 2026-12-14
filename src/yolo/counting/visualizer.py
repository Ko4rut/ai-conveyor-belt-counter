import numpy as np

from ultralytics.engine.results import Results

from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.visualizer import CountingOverlay


class CountingVisualizer(CountingOverlay):
    """Trực quan hóa kết quả đếm trên video."""

    def render(
        self,
        frame: np.ndarray,
        result: Results,
        counter: TriggerZoneCounter
    ) -> np.ndarray:

        config = counter.config
        height, width = frame.shape[:2]

        display_frame = frame.copy()

        # Hiển thị segmentation mask.
        if result.masks is not None:
            display_frame = result.plot(
                boxes=False,
                labels=False,
                conf=False,
                masks=True
            )

            # Giữ ảnh gốc phía trên đường đếm.
            display_frame[:config.line_y] = (
                frame[:config.line_y]
            )

        self.draw_counting_zone(
            display_frame,
            config.line_y,
            config.trigger_buffer,
            config.belt_divider
        )

        self.draw_counts(
            display_frame,
            counter.count_a,
            counter.count_b,
            counter.total
        )

        return display_frame
