import csv
import filecmp
import json
import shutil
from pathlib import Path

from configs.dataset import DatasetConfig
from .model import DatasetSample, SPLITS


class DatasetBuilder:
    """Tạo thư mục YOLO, sao chép ảnh và ghi manifest."""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def build(self, samples: list[DatasetSample]) -> Path:
        root = Path(self.config.output_dir).resolve()
        input_dir = Path(self.config.input_dir).resolve()
        report = Path(self.config.report_path).resolve()

        # Không cho phép đầu ra chồng lấn dữ liệu nguồn.
        if (root == input_dir or root in input_dir.parents
                or input_dir in root.parents or root in report.parents):
            raise ValueError("Dataset output overlaps input data")

        expected_images = set()
        expected_labels = set()
        for sample in samples:
            source = sample.frame.image_path.resolve()
            if not source.is_file() or source.parent != input_dir:
                raise ValueError(f"Invalid filtered image path: {source}")

            image = root / sample.image_path
            label = root / sample.label_path
            if image in expected_images or label in expected_labels:
                raise ValueError(f"Duplicate dataset filename or label stem: {image}")
            expected_images.add(image)
            expected_labels.add(label)

        # Không xóa ảnh hoặc nhãn từ lần chạy trước.
        for split in SPLITS:
            image_dir = root / "images" / split
            label_dir = root / "labels" / split
            for directory, expected in (
                (image_dir, expected_images), (label_dir, expected_labels)
            ):
                if directory.resolve() != directory:
                    raise ValueError(f"Symlink output directory: {directory}")
                if directory.exists():
                    extras = set(directory.iterdir()) - expected
                    if extras:
                        raise RuntimeError(f"Unexpected files in dataset: {sorted(extras)}")

        # Kiểm tra tất cả đích trước khi sao chép để tránh ghi đè ảnh đã gán nhãn.
        for sample in samples:
            destination = root / sample.image_path
            label = root / sample.label_path
            if destination.is_symlink() or label.is_symlink():
                raise ValueError(f"Symlink dataset path: {destination}")
            if destination.exists():
                if not destination.is_file() or not filecmp.cmp(
                    sample.frame.image_path, destination, shallow=False
                ):
                    raise RuntimeError(f"Existing dataset image differs: {destination}")
            elif label.exists():
                raise RuntimeError(f"Label exists without dataset image: {label}")

        for split in SPLITS:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)

        for sample in samples:
            destination = root / sample.image_path
            if not destination.exists():
                shutil.copy2(sample.frame.image_path, destination)

        return self.export_manifest(samples)

    def export_manifest(self, samples: list[DatasetSample]) -> Path:
        """Lưu mapping video, ảnh, nhãn và split để truy xuất nguồn gốc."""
        root = Path(self.config.output_dir)
        path = root / "dataset_manifest.csv"
        if path.is_symlink():
            raise ValueError(f"Symlink manifest: {path}")
        fields = [
            "source_video", "frame_index", "timestamp_seconds",
            "filtered_image_path", "split", "image_path", "label_path",
            "width", "height"
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for sample in samples:
                frame = sample.frame
                writer.writerow({
                    "source_video": frame.source_video,
                    "frame_index": frame.frame_index,
                    "timestamp_seconds": frame.timestamp_seconds,
                    "filtered_image_path": frame.image_path.as_posix(),
                    "split": sample.split,
                    "image_path": sample.image_path.as_posix(),
                    "label_path": sample.label_path.as_posix(),
                    "width": frame.width,
                    "height": frame.height,
                })
        return path

    def export_yaml(self) -> Path:
        """Chỉ gọi khi nhãn đã vượt qua bước kiểm tra định dạng."""
        root = Path(self.config.output_dir)
        path = root / "data.yaml"
        if path.is_symlink():
            raise ValueError(f"Symlink YAML: {path}")
        # JSON string là scalar YAML hợp lệ, xử lý được đường dẫn có dấu cách.
        lines = [
            f"path: {json.dumps(root.resolve().as_posix(), ensure_ascii=False)}",
            "train: images/train",
            "val: images/val",
            "test: images/test",
            "names:",
        ]
        for index, name in enumerate(self.config.class_names):
            lines.append(f"  {index}: {json.dumps(name, ensure_ascii=False)}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
