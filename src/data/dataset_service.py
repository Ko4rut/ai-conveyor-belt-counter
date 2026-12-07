import csv
import math
from collections import Counter
from pathlib import Path

from configs.dataset import DatasetConfig
from .extraction.model import FrameMetadata
from .dataset.dataset_splitter import DatasetSplitter
from .dataset.dataset_builder import DatasetBuilder
from .dataset.dataset_validator import DatasetValidator
from .dataset.model import SPLITS


class DatasetService:
    """Điều phối chuẩn bị dataset từ báo cáo Filtering."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.splitter = DatasetSplitter(config)
        self.builder = DatasetBuilder(config)
        self.validator = DatasetValidator(config)

    def load_frames(self) -> list[FrameMetadata]:
        """Chỉ lấy ảnh được chấp nhận từ filtering_report.csv."""
        report_path = Path(self.config.report_path)
        frames = []

        with report_path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {
                "source_video", "frame_index", "timestamp_seconds",
                "accepted", "output_path", "width", "height"
            }
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Invalid filtering report schema")

            for row in reader:
                accepted = row["accepted"].strip().lower()
                if accepted not in ("true", "false"):
                    raise ValueError(f"Invalid accepted value: {row['accepted']}")
                if accepted == "false":
                    continue
                if not row["output_path"].strip():
                    raise ValueError("Accepted frame has no output path")

                frame = FrameMetadata(
                    source_video=row["source_video"],
                    frame_index=int(row["frame_index"]),
                    timestamp_seconds=float(row["timestamp_seconds"]),
                    image_path=Path(row["output_path"]),
                    width=int(row["width"]),
                    height=int(row["height"])
                )
                if (not frame.source_video or frame.frame_index < 0
                        or not math.isfinite(frame.timestamp_seconds)
                        or frame.timestamp_seconds < 0
                        or min(frame.width, frame.height) <= 0):
                    raise ValueError(f"Invalid frame metadata: {frame}")
                frames.append(frame)

        if not frames:
            raise ValueError("No accepted frames in filtering report")
        return frames

    def run(self, validate_labels: bool = False) -> Path:
        """Chuẩn bị ảnh; chỉ xuất YAML khi kiểm tra nhãn thành công."""
        frames = self.load_frames()
        samples = self.splitter.split(frames)
        manifest = self.builder.build(samples)
        self.validator.validate_images(samples)

        counts = Counter(sample.split for sample in samples)
        print("\nDataset Summary")
        for split in SPLITS:
            videos = {s.frame.source_video for s in samples if s.split == split}
            print(f"{split}: {counts[split]} images, {len(videos)} videos "
                  f"({counts[split] / len(samples) * 100:.2f}%)")
        print(f"Total: {len(samples)} images")
        print(f"Manifest: {manifest}")

        if validate_labels:
            objects = self.validator.validate_labels(samples)
            yaml_path = self.builder.export_yaml()
            print(f"Polygon counts: {objects}")
            print(f"YOLO config: {yaml_path}")
        else:
            print("Images prepared; annotations still required before training.")

        return manifest
