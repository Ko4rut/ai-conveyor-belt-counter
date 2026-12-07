from dataclasses import dataclass
from pathlib import Path


@dataclass
class FrameMetadata:
    """Thông tin của một frame được trích xuất từ video."""

    # Tên video nguồn
    source_video: str

    # Vị trí frame trong video, bắt đầu từ 0
    frame_index: int

    # Thời điểm xuất hiện của frame (giây)
    timestamp_seconds: float

    # Đường dẫn ảnh sau khi lưu
    image_path: Path

    # Kích thước ảnh
    width: int
    height: int