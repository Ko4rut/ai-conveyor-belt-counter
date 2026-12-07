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


@pytest.fixture
def pattern_image():
    """Ảnh bàn cờ BGR 64 x 48 có đường biên rõ ràng, không dùng ảnh thật."""
    rows, cols = np.indices((48, 64))
    gray = (((rows // 8 + cols // 8) % 2) * 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


@pytest.fixture
def frame_factory(tmp_path):
    """Tạo metadata giả lập; không ghi ảnh trừ khi test yêu cầu."""
    from src.data.extraction.model import FrameMetadata

    def create(index=0, source_video="a.mp4"):
        name = f"{Path(source_video).stem}_frame_{index:06d}.png"
        return FrameMetadata(
            source_video=source_video, frame_index=index,
            timestamp_seconds=index / 60.0,
            image_path=tmp_path / "extracted" / "images" / name,
            width=64, height=48
        )
    return create
