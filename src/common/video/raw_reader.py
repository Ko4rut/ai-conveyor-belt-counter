from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from .model import VideoMetadata


class RawVideoReader:
    def __init__(self, video_path: str | Path):
        self.video_path = Path(video_path)
        self.capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if not self.video_path.is_file():
            raise FileNotFoundError(self.video_path)

        self.close()
        self.capture = cv2.VideoCapture(str(self.video_path))

        if not self.capture.isOpened():
            self.close()
            raise RuntimeError(
                f"Cannot open video: {self.video_path}"
            )

    def close(self) -> None:
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def read_metadata(self) -> VideoMetadata:
        if self.capture is None:
            raise RuntimeError("Video is not opened")

        return VideoMetadata(
            filename=self.video_path.name,
            path=self.video_path,
            width=int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=self.capture.get(cv2.CAP_PROP_FPS),
            frame_count=int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        )

    def read_frame(self, index: int) -> np.ndarray:
        if self.capture is None:
            raise RuntimeError("Video is not opened")

        frame_count = int(
            self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        if not 0 <= index < frame_count:
            raise IndexError(f"Invalid frame index: {index}")

        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)

        success, frame = self.capture.read()

        if not success:
            raise RuntimeError(f"Cannot read frame: {index}")

        return frame

    def iter_frames(self) -> Iterator[np.ndarray]:
        """Yield từng frame BGR từ vị trí hiện tại; không tự tua lại video.

        Dừng khi OpenCV không đọc được frame tiếp theo. OpenCV không luôn
        phân biệt được cuối video với lỗi giải mã. Dùng trong context manager
        để giải phóng video kể cả khi dừng vòng lặp sớm.
        """
        capture = self.capture

        if capture is None or not capture.isOpened():
            raise RuntimeError("Video is not opened")

        while True:
            if self.capture is not capture or not capture.isOpened():
                raise RuntimeError("Video was closed or reopened during iteration")

            success, frame = capture.read()

            if not success:
                break

            yield frame

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
