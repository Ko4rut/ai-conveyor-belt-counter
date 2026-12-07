import csv
import math
import re
import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from skimage.metrics import structural_similarity

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from ..dataset.dataset_splitter import DatasetSplitter
from ..dataset.dataset_validator import DatasetValidator
from ..dataset.model import DatasetSample, SPLITS
from ..extraction.model import FrameMetadata
from .model import AnnotationMatch


class AnnotationImporter:
    """Đối chiếu toàn bộ export với manifest trước khi sao chép nhãn."""

    EXPORT_SPLITS = {"train": "train", "val": "valid", "test": "test"}
    IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
    NAME_PATTERN = re.compile(
        r"(?P<stem>.+)_(?P<ext>jpg|jpeg|png)\.rf\.[0-9a-fA-F]+"
    )

    def __init__(self, config: AnnotationConfig, dataset_config: DatasetConfig):
        self.config = config
        self.dataset_config = dataset_config
        self.root = Path(dataset_config.output_dir).resolve()
        self.export = Path(config.export_dir).resolve()
        self.validator = DatasetValidator(dataset_config)

    def validate_config(self) -> None:
        if (self.root == self.export or self.root in self.export.parents
                or self.export in self.root.parents):
            raise ValueError("Annotation source and destination must not overlap")
        if not 0 <= self.config.min_image_ssim <= 1:
            raise ValueError("Invalid image SSIM threshold")
        if not math.isfinite(self.config.max_image_mae) or self.config.max_image_mae < 0:
            raise ValueError("Invalid image MAE threshold")

        data = yaml.safe_load((self.export / "data.yaml").read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("Invalid Roboflow data.yaml")
        names = data.get("names")
        if isinstance(names, dict):
            if set(names) != set(range(len(names))):
                raise ValueError("Invalid class IDs")
            names = [names[index] for index in range(len(names))]
        if (names != list(self.dataset_config.class_names)
                or data.get("nc", len(self.dataset_config.class_names))
                != len(self.dataset_config.class_names)):
            raise ValueError("Roboflow classes do not match dataset configuration")

    def load_manifest(self) -> list[DatasetSample]:
        """Khôi phục sample và xác minh split theo cấu hình hiện tại."""
        rows = []
        path = self.root / "dataset_manifest.csv"
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {
                "source_video", "frame_index", "timestamp_seconds", "filtered_image_path",
                "split", "image_path", "label_path", "width", "height"
            }
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Invalid dataset manifest schema")
            rows = list(reader)

        frames = []
        manifest_paths = {}
        for row in rows:
            frame = FrameMetadata(
                source_video=row["source_video"],
                frame_index=int(row["frame_index"]),
                timestamp_seconds=float(row["timestamp_seconds"]),
                image_path=Path(row["filtered_image_path"]),
                width=int(row["width"]),
                height=int(row["height"])
            )
            if (frame.frame_index < 0 or min(frame.width, frame.height) <= 0
                    or not math.isfinite(frame.timestamp_seconds) or frame.timestamp_seconds < 0):
                raise ValueError(f"Invalid manifest metadata: {frame}")
            key = (frame.source_video, frame.frame_index)
            if key in manifest_paths:
                raise ValueError(f"Duplicate manifest frame: {key}")
            manifest_paths[key] = (row["split"], row["image_path"], row["label_path"])
            frames.append(frame)

        samples = DatasetSplitter(self.dataset_config).split(frames)
        for sample in samples:
            key = (sample.frame.source_video, sample.frame.frame_index)
            if manifest_paths[key] != (
                sample.split, sample.image_path.as_posix(), sample.label_path.as_posix()
            ):
                raise ValueError(f"Manifest split or paths do not match configuration: {key}")
        self.validator.validate_images(samples)
        return samples

    @classmethod
    def original_name(cls, path: Path) -> str:
        """Khôi phục tên ảnh gốc từ tên file export của Roboflow."""
        match = cls.NAME_PATTERN.fullmatch(path.stem)
        if match is None:
            raise ValueError(f"Unsupported Roboflow filename: {path.name}")
        return f"{match['stem']}.{match['ext']}"

    def compare_images(self, original_path: Path, export_path: Path) -> tuple[float, float]:
        """Kiểm tra kích thước, MAE màu và SSIM; không sửa ảnh nguồn."""
        original = cv2.imread(str(original_path))
        exported = cv2.imread(str(export_path))
        if original is None or exported is None:
            raise RuntimeError(f"Cannot read matched image pair: {export_path}")
        if original.shape != exported.shape:
            raise ValueError(f"Image dimensions differ: {export_path}")
        mae = float(cv2.absdiff(original, exported).mean())
        if mae == 0.0:
            return 1.0, 0.0

        # Dùng ảnh xám thu nhỏ để kiểm tra sự thay đổi cấu trúc.
        height, width = original.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if min(size) < 7:
            raise ValueError(f"Image too small for SSIM: {export_path}")

        def preprocess(image: np.ndarray) -> np.ndarray:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

        score = float(structural_similarity(
            preprocess(original), preprocess(exported), data_range=255
        ))
        if score < self.config.min_image_ssim or mae > self.config.max_image_mae:
            raise ValueError(
                f"Image content differs: {export_path}; SSIM={score:.4f}, MAE={mae:.4f}"
            )
        return score, mae

    def index_export(self) -> dict[str, tuple[str, Path, Path]]:
        """Lập chỉ mục ảnh và nhãn; không ghép gần đúng hoặc bỏ qua file dư."""
        index = {}
        for split, directory in self.EXPORT_SPLITS.items():
            image_dir = self.export / directory / "images"
            label_dir = self.export / directory / "labels"
            if not image_dir.is_dir() or not label_dir.is_dir():
                raise FileNotFoundError(f"Missing export directories for {directory}")
            images = sorted(p for p in image_dir.iterdir()
                            if p.is_file() and p.suffix.lower() in self.IMAGE_SUFFIXES)
            labels = {p for p in label_dir.glob("*.txt") if p.is_file()}
            expected_labels = {label_dir / p.with_suffix(".txt").name for p in images}
            if labels != expected_labels:
                raise ValueError(f"Missing or orphan export labels in {directory}")
            if len(expected_labels) != len(images):
                raise ValueError(f"Duplicate export label stem in {directory}")

            for image in images:
                name = self.original_name(image)
                if name in index:
                    raise ValueError(f"Duplicate exported image: {name}")
                index[name] = (split, image, label_dir / image.with_suffix(".txt").name)
        return index

    def plan(self) -> list[AnnotationMatch]:
        """Kiểm tra tất cả cặp trước khi ghi bất kỳ nhãn nào."""
        self.validate_config()
        samples = self.load_manifest()
        index = self.index_export()
        names = {sample.image_path.name for sample in samples}
        if len(names) != len(samples):
            raise ValueError("Duplicate original image names in manifest")
        if names != set(index):
            missing = sorted(names - set(index))
            extra = sorted(set(index) - names)
            raise ValueError(f"Export coverage mismatch; missing={missing}, extra={extra}")

        expected_labels = {self.root / sample.label_path for sample in samples}
        actual_labels = {
            p for split in SPLITS
            for p in (self.root / "labels" / split).glob("*.txt")
        }
        if actual_labels - expected_labels:
            raise ValueError("Unexpected labels in destination dataset")

        matches = []
        for sample in samples:
            split, image, label = index[sample.image_path.name]
            if split != sample.split:
                raise ValueError(f"Split mismatch: {image.name}: {split} != {sample.split}")

            score, mae = self.compare_images(self.root / sample.image_path, image)
            count = self.validator.validate_label(label)
            if count == 0 and not self.config.allow_empty_labels:
                raise ValueError(f"Empty annotation requires manual confirmation: {label}")

            destination = self.root / sample.label_path
            if destination.resolve() != destination:
                raise ValueError(f"Symlink destination label: {destination}")
            status = "imported"
            if destination.exists():
                if not destination.is_file() or destination.read_bytes() != label.read_bytes():
                    raise RuntimeError(f"Existing label differs: {destination}")
                status = "unchanged"

            matches.append(AnnotationMatch(
                sample, image, label, destination, count, score, mae, status
            ))

        totals = Counter()
        for match in matches:
            totals[match.sample.split] += match.polygon_count
        if not all(totals[split] for split in SPLITS):
            raise ValueError("At least one split has no annotated objects")
        return matches

    def import_labels(self, matches: list[AnnotationMatch]) -> None:
        """Chỉ tạo nhãn mới; không ghi đè file có sẵn."""
        for match in matches:
            path = match.destination_label
            if match.status == "unchanged":
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with match.export_label.open("rb") as source, path.open("xb") as destination:
                shutil.copyfileobj(source, destination)
