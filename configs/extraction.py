from dataclasses import dataclass
from pathlib import Path


@dataclass
class ExtractionConfig:
    """Cấu hình quá trình trích xuất frame."""

    video_dir: Path = Path("data/raw/videos")
    output_dir: Path = Path("data/extracted/images")

    # Số ảnh lấy mẫu trên mỗi giây video
    sampling_fps: float = 3.0

    # Định dạng ảnh đầu ra
    image_format: str = "jpg"