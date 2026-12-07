from dataclasses import dataclass
from pathlib import Path


@dataclass
class FilteringConfig:
    """Cấu hình quá trình sàng lọc frame."""

    # Thư mục chứa ảnh đã trích xuất
    input_dir: Path = Path("data/extracted/images")

    # File metadata của các frame đã trích xuất
    metadata_path: Path = Path(
        "data/extracted/frame_metadata.csv"
    )

    # Thư mục lưu ảnh sau khi sàng lọc
    output_dir: Path = Path("data/filtered/images")

    # Ngưỡng đánh giá độ mờ
    blur_threshold: float = 40.0

    # Ngưỡng đánh giá độ tương đồng
    similarity_threshold: float = 0.95

    # Kích thước ảnh dùng để tính SSIM
    similarity_image_size: tuple[int, int] = (270, 480)

    # Bật hoặc tắt chức năng loại ảnh
    enable_blur_filter: bool = False
    enable_duplicate_filter: bool = False