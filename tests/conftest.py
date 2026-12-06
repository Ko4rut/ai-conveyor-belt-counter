"""Fixtures dùng chung cho các bài kiểm thử video."""
from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def video_factory(tmp_path):
    """Tạo video MP4 nhỏ trong thư mục tạm, có nội dung thay đổi theo frame."""
    def create(name="sample.mp4", fps=30.0, frame_count=30):
        directory = tmp_path / "videos"
        directory.mkdir(exist_ok=True)
        path = directory / name
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48)
        )
        try:
            if not writer.isOpened():
                pytest.fail("OpenCV cannot create MP4 test video (mp4v codec)")
            for index in range(frame_count):
                # Mức sáng khác nhau giúp kiểm tra đã đọc đúng frame.
                frame = np.full((48, 64, 3), (index * 5) % 200 + 20,
                                dtype=np.uint8)
                writer.write(frame)
        finally:
            writer.release()
        assert path.is_file() and path.stat().st_size > 0
        return path
    return create


@pytest.fixture
def sample_video(video_factory) -> Path:
    """Video 30 frame, 30 FPS, kích thước 64 x 48."""
    return video_factory()
