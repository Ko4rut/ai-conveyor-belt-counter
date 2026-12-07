from dataclasses import dataclass
from pathlib import Path

from ..dataset.model import DatasetSample


@dataclass
class AnnotationMatch:
    """Kết quả đối chiếu một ảnh và nhãn trước khi import."""

    sample: DatasetSample
    export_image: Path
    export_label: Path
    destination_label: Path
    polygon_count: int
    image_ssim: float
    image_mae: float
    status: str
