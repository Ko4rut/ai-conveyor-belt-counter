from dataclasses import dataclass
from pathlib import Path


@dataclass
class AnnotationConfig:
    """Cấu hình nhập nhãn từ Roboflow."""

    export_dir: Path = Path("datasets/roboflow-export")

    # Ngưỡng kiểm tra ảnh tương ứng; cho phép sai khác do nén JPEG.
    min_image_ssim: float = 0.98
    max_image_mae: float = 5.0

    # Chỉ bật sau khi xác nhận mọi nhãn rỗng là ảnh không có đối tượng.
    allow_empty_labels: bool = False
