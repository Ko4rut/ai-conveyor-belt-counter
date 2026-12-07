from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..extraction.model import FrameMetadata


Split = Literal["train", "val", "test"]
SPLITS = ("train", "val", "test")


@dataclass
class DatasetSample:
    """Một frame đã được phân vào một tập dữ liệu."""

    # image_path trong frame trỏ đến ảnh đã qua Filtering.
    frame: FrameMetadata
    split: Split

    @property
    def image_path(self) -> Path:
        """Đường dẫn tương đối trong dataset đích."""
        return Path("images") / self.split / self.frame.image_path.name

    @property
    def label_path(self) -> Path:
        """Vị trí file nhãn sẽ được tạo ở giai đoạn Annotation."""
        return Path("labels") / self.split / self.frame.image_path.with_suffix(".txt").name
