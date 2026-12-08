import cv2
import numpy as np

from ultralytics.engine.results import Results

from src.common.counting.counter import TriggerZoneCounter


class CountingVisualizer:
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

    @staticmethod
    def draw_counting_zone(
        frame: np.ndarray,
        line_y: int,
        trigger_buffer: int,
        belt_divider: int
    ) -> None:

        height, width = frame.shape[:2]

        # Counting Line.
        cv2.line(
            frame,
            (0, line_y),
            (width - 1, line_y),
            (255, 255, 255),
            2
        )

        # Biên dưới Trigger Zone.
        cv2.line(
            frame,
            (0, line_y + trigger_buffer),
            (width - 1, line_y + trigger_buffer),
            (0, 255, 255),
            2
        )

        # Belt Divider.
        cv2.line(
            frame,
            (belt_divider, 0),
            (belt_divider, height - 1),
            (255, 150, 0),
            2
        )

    @staticmethod
    def draw_counts(
        frame: np.ndarray,
        count_a: int,
        count_b: int,
        total: int
    ) -> None:

        height, width = frame.shape[:2]

        # Background cho bảng đếm.
        cv2.rectangle(
            frame,
            (0, 0),
            (width - 1, 100),
            (30, 30, 30),
            -1
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        cv2.putText(
            frame,
            f"BELT A: {count_a}",
            (30, 65),
            font,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"BELT B: {count_b}",
            (width // 2 + 30, 65),
            font,
            1.2,
            (255, 150, 0),
            3
        )

        cv2.putText(
            frame,
            f"TOTAL: {total}",
            (30, height - 40),
            font,
            1.2,
            (255, 255, 255),
            3
        )