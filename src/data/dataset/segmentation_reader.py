from dataclasses import dataclass
from pathlib import Path

import numpy as np

from configs.dataset import DatasetConfig
from .dataset_validator import DatasetValidator
from .model import DatasetSample


@dataclass
class SegmentationInstance:
    """Một instance; ID dòng chỉ có ý nghĩa trong một ảnh, không phải track ID."""

    line_number: int
    class_id: int
    points: np.ndarray

    @property
    def area_ratio(self) -> float:
        """Diện tích shoelace trên hệ tọa độ chuẩn hóa."""
        x, y = self.points.T
        # Dời gốc tọa độ để giảm sai số khi polygon rất nhỏ.
        x, y = x - x[0], y - y[0]
        return float(abs(np.dot(x, np.roll(y, -1)) -
                         np.dot(y, np.roll(x, -1))) / 2)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        low = self.points.min(axis=0)
        high = self.points.max(axis=0)
        return float(low[0]), float(low[1]), float(high[0]), float(high[1])


class SegmentationReader:
    """Đọc polygon YOLO từ dataset chính thức."""

    def __init__(self, config: DatasetConfig):
        self.root = Path(config.output_dir)
        self.validator = DatasetValidator(config)

    def read(self, sample: DatasetSample) -> list[SegmentationInstance]:
        path = self.root / sample.label_path
        self.validator.validate_label(path)
        instances = []
        for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            points = np.asarray(fields[1:], dtype=np.float64).reshape(-1, 2)
            instances.append(SegmentationInstance(number, int(fields[0]), points))
        return instances
