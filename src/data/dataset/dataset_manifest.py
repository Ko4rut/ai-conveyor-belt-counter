import csv
import math
from pathlib import Path

from configs.dataset import DatasetConfig
from ..extraction.model import FrameMetadata
from .dataset_splitter import DatasetSplitter
from .dataset_validator import DatasetValidator
from .model import DatasetSample


class DatasetManifest:
    """Đọc manifest đã tạo và xác minh dataset, không ghi file."""

    def __init__(self, config: DatasetConfig):
        self.dataset_config = config
        self.root = Path(config.output_dir).resolve()
        self.validator = DatasetValidator(config)

    def load(self) -> list[DatasetSample]:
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
