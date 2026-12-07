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

    # Báo cáo khảo sát được lưu ngoài thư mục export và dataset đích.
    audit_output_dir: Path = Path("datasets/annotation-audit")

    # Ngưỡng cảnh báo diện tích polygon theo pixel vuông, không tự loại nhãn.
    small_polygon_area_px: float = 16.0

    # Export đã làm sạch, luôn tách biệt với export ban đầu.
    cleaned_export_dir: Path = Path("datasets/roboflow-cleaned")
