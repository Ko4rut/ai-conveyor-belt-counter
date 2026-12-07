import math
from pathlib import Path

import cv2

from configs.dataset import DatasetConfig
from .model import DatasetSample, SPLITS


class DatasetValidator:
    """Kiểm tra tính nhất quán của ảnh, split và nhãn segmentation."""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def validate_images(self, samples: list[DatasetSample]) -> None:
        root = Path(self.config.output_dir)
        video_splits = {}
        seen_images = set()
        seen_labels = set()
        counts = dict.fromkeys(SPLITS, 0)

        for sample in samples:
            if sample.split not in SPLITS:
                raise ValueError(f"Invalid split: {sample.split}")
            previous = video_splits.setdefault(sample.frame.source_video, sample.split)
            if previous != sample.split:
                raise ValueError(f"Video leakage: {sample.frame.source_video}")
            if sample.image_path in seen_images or sample.label_path in seen_labels:
                raise ValueError(f"Duplicate dataset sample: {sample.image_path}")
            seen_images.add(sample.image_path)
            seen_labels.add(sample.label_path)

            path = root / sample.image_path
            image = cv2.imread(str(path))
            if image is None:
                raise RuntimeError(f"Cannot read dataset image: {path}")
            if image.shape[:2] != (sample.frame.height, sample.frame.width):
                raise ValueError(f"Image dimensions do not match metadata: {path}")
            counts[sample.split] += 1

        if not all(counts.values()):
            raise ValueError(f"Empty dataset split: {counts}")

    def validate_label(self, path: Path) -> int:
        """Kiểm tra một file YOLO segmentation, trả về số polygon."""
        if not path.is_file():
            raise FileNotFoundError(f"Missing annotation: {path}")

        count = 0
        for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue

            fields = line.split()
            error = f"Invalid segmentation label: {path}:{line_number}"
            # class_id + tối thiểu 3 cặp tọa độ x, y.
            if len(fields) < 7 or (len(fields) - 1) % 2:
                raise ValueError(error)
            try:
                class_id = int(fields[0])
                coords = [float(value) for value in fields[1:]]
            except ValueError as exc:
                raise ValueError(error) from exc

            if not 0 <= class_id < len(self.config.class_names):
                raise ValueError(error)
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in coords):
                raise ValueError(error)

            points = list(zip(coords[::2], coords[1::2]))
            area = abs(sum(
                x1 * y2 - x2 * y1
                for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
            )) / 2
            if len(set(points)) < 3 or area == 0:
                raise ValueError(error)
            count += 1

        # File rỗng chỉ hợp lệ nếu người gán nhãn xác nhận ảnh nền.
        return count

    def validate_labels(self, samples: list[DatasetSample]) -> dict[str, int]:
        """Kiểm tra tất cả nhãn; không tự sinh file nhãn rỗng."""
        if not self.config.class_names or any(not name.strip() for name in self.config.class_names):
            raise ValueError("Invalid class names")
        if len(set(self.config.class_names)) != len(self.config.class_names):
            raise ValueError("Duplicate class names")

        root = Path(self.config.output_dir)
        expected = {root / sample.label_path for sample in samples}
        actual = {
            path for split in SPLITS
            for path in (root / "labels" / split).glob("*.txt")
        }
        missing = expected - actual
        extra = actual - expected
        if missing:
            raise FileNotFoundError(f"Missing annotations: {len(missing)}; first: {sorted(missing)[0]}")
        if extra:
            raise ValueError(f"Orphan annotations: {sorted(extra)}")

        counts = dict.fromkeys(SPLITS, 0)
        for sample in samples:
            counts[sample.split] += self.validate_label(root / sample.label_path)
        if not all(counts.values()):
            raise ValueError(f"No annotated objects in one or more splits: {counts}")
        return counts
