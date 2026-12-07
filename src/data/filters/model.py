from dataclasses import dataclass
from pathlib import Path

from ..extraction.model import FrameMetadata


@dataclass
class FilterResult:
    """Lưu kết quả sàng lọc của một frame."""

    # Thông tin frame gốc
    frame: FrameMetadata

    # Điểm đánh giá độ mờ
    blur_score: float

    # Kết quả quyết định giữ hoặc loại frame
    accepted: bool

    # Điểm tương đồng với ảnh tham chiếu
    similarity_score: float | None = None

    # Đường dẫn ảnh được sử dụng để so sánh
    reference_image: Path | None = None

    # Lý do giữ hoặc loại frame
    reason: str = ""

    # Đường dẫn ảnh sau khi sàng lọc
    output_path: Path | None = None