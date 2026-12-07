from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, median

from configs.dataset import DatasetConfig
from ..dataset.dataset_manifest import DatasetManifest
from ..dataset.dataset_validator import DatasetValidator
from ..dataset.model import DatasetSample, SPLITS
from ..dataset.segmentation_reader import SegmentationReader


@dataclass
class AnalysisResult:
    """Các bảng thống kê trong bộ nhớ, không bắt buộc xuất CSV."""

    samples: list[DatasetSample]
    images: list[dict]
    instances: list[dict]
    by_split: list[dict]
    by_video: list[dict]
    by_class: list[dict]


class DatasetAnalyzer:
    """Phân tích annotation đã import, không thay đổi dữ liệu."""

    def __init__(self, config: DatasetConfig):
        self.config = config
        self.reader = SegmentationReader(config)

    @staticmethod
    def summarize(rows: list[dict]) -> dict:
        counts = [row["instance_count"] for row in rows]
        return {
            "images": len(rows),
            "videos": len({row["source_video"] for row in rows}),
            "instances": sum(counts),
            "min_instances": min(counts),
            "max_instances": max(counts),
            "mean_instances": round(mean(counts), 2),
            "median_instances": median(counts),
            "empty_images": sum(count == 0 for count in counts),
        }

    def run(self) -> AnalysisResult:
        samples = DatasetManifest(self.config).load()
        expected_counts = DatasetValidator(self.config).validate_labels(samples)
        images, instances = [], []
        for sample in samples:
            frame = sample.frame
            labels = self.reader.read(sample)
            base = {
                "split": sample.split,
                "source_video": frame.source_video,
                "frame_index": frame.frame_index,
                "timestamp_seconds": frame.timestamp_seconds,
                "image_path": sample.image_path.as_posix(),
            }
            images.append({
                **base, "width": frame.width, "height": frame.height,
                "instance_count": len(labels),
            })
            for instance in labels:
                x0, y0, x1, y1 = instance.bounds
                ratio = instance.area_ratio
                instances.append({
                    **base,
                    "line_number": instance.line_number,
                    "class_id": instance.class_id,
                    "class_name": self.config.class_names[instance.class_id],
                    "vertices": len(set(map(tuple, instance.points))),
                    "bbox_width_px": (x1 - x0) * frame.width,
                    "bbox_height_px": (y1 - y0) * frame.height,
                    "bbox_width_norm": x1 - x0,
                    "bbox_height_norm": y1 - y0,
                    "area_px": ratio * frame.width * frame.height,
                    "area_pct": ratio * 100,
                    # Tâm bounding box, không phải trọng tâm polygon.
                    "center_x": (x0 + x1) / 2,
                    "center_y": (y0 + y1) / 2,
                })

        by_split = []
        for split in SPLITS:
            summary = self.summarize([row for row in images if row["split"] == split])
            if summary["instances"] != expected_counts[split]:
                raise RuntimeError(f"Annotation count changed during analysis: {split}")
            by_split.append({"split": split, **summary})
        by_split.append({"split": "total", **self.summarize(images)})

        groups = defaultdict(list)
        for row in images:
            groups[(row["split"], row["source_video"])].append(row)
        by_video = [
            {"split": split, "source_video": video, **self.summarize(rows)}
            for (split, video), rows in sorted(groups.items())
        ]
        by_class = [
            {"split": split, "class_id": index, "class_name": name,
             "instances": sum(row["split"] == split and row["class_id"] == index
                              for row in instances)}
            for split in SPLITS
            for index, name in enumerate(self.config.class_names)
        ]
        return AnalysisResult(samples, images, instances, by_split, by_video, by_class)
