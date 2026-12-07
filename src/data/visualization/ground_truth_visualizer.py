from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from configs.dataset import DatasetConfig
from configs.visualization import VisualizationConfig
from ..dataset.model import DatasetSample, SPLITS
from ..dataset.segmentation_reader import SegmentationReader


@dataclass
class GroundTruthPreview:
    sample: DatasetSample
    original_rgb: np.ndarray
    overlay_rgb: np.ndarray
    instance_count: int


class GroundTruthVisualizer:
    """Vẽ segmentation vào bản sao ảnh, trả về RGB để hiển thị bằng Matplotlib."""

    # Màu BGR xen kẽ để phân biệt instance liền kề.
    COLORS = ((0, 210, 255), (255, 100, 30), (80, 220, 40),
              (230, 60, 210), (0, 140, 255), (255, 220, 60))

    def __init__(self, dataset: DatasetConfig, config: VisualizationConfig | None = None):
        self.dataset = dataset
        self.config = config or VisualizationConfig()
        self.reader = SegmentationReader(dataset)
        if not 0 <= self.config.alpha <= 1 or self.config.outline_thickness < 1:
            raise ValueError("Invalid visualization configuration")

    @staticmethod
    def select_samples(samples: list[DatasetSample], split: str | None = None,
                       source_video: str | None = None) -> list[DatasetSample]:
        if split is not None and split not in SPLITS:
            raise ValueError(f"Invalid split: {split}")
        return sorted(
            (s for s in samples if (split is None or s.split == split)
             and (source_video is None or s.frame.source_video == source_video)),
            key=lambda s: (s.frame.source_video, s.frame.frame_index)
        )

    @classmethod
    def sample_by_video(cls, samples: list[DatasetSample], per_video: int = 2,
                        split: str | None = None) -> list[DatasetSample]:
        """Lấy frame trải đều theo thời gian, có thể tái lập."""
        if per_video < 1:
            raise ValueError("per_video must be positive")
        groups = defaultdict(list)
        for sample in cls.select_samples(samples, split=split):
            groups[sample.frame.source_video].append(sample)
        selected = []
        for group in groups.values():
            count = min(per_video, len(group))
            indices = ([len(group) // 2] if count == 1 else
                       np.rint(np.linspace(0, len(group) - 1, count)).astype(int))
            selected.extend(group[int(index)] for index in indices)
        return selected

    @staticmethod
    def pixel_points(points: np.ndarray, width: int, height: int) -> np.ndarray:
        pixels = np.rint(points * np.array([width, height])).astype(np.int32)
        return np.clip(pixels, [0, 0], [width - 1, height - 1]).astype(np.int32)

    def render(self, sample: DatasetSample) -> GroundTruthPreview:
        path = Path(self.dataset.output_dir) / sample.image_path
        original = cv2.imread(str(path))
        if original is None:
            raise RuntimeError(f"Cannot read image: {path}")
        height, width = original.shape[:2]
        if (width, height) != (sample.frame.width, sample.frame.height):
            raise ValueError(f"Image dimensions differ from manifest: {path}")
        labels = self.reader.read(sample)
        overlay = original.copy()
        shapes = [
            (instance, self.pixel_points(instance.points, width, height),
             self.COLORS[index % len(self.COLORS)])
            for index, instance in enumerate(labels)
        ]

        if self.config.show_mask:
            mask = original.copy()
            for _, points, color in shapes:
                cv2.fillPoly(mask, [points], color)
            overlay = cv2.addWeighted(original, 1 - self.config.alpha,
                                      mask, self.config.alpha, 0)

        # Vẽ biên sau mask để giữ rõ biên của các instance chồng lấp.
        for instance, points, color in shapes:
            if self.config.show_outline:
                cv2.polylines(overlay, [points], True, color,
                              self.config.outline_thickness, cv2.LINE_AA)
            text = []
            if self.config.show_class_name:
                text.append(self.dataset.class_names[instance.class_id])
            if self.config.show_instance_id:
                text.append(f"#{instance.line_number}")
            if text:
                x, y = points.min(axis=0)
                origin = (int(x), max(12, int(y) - 4))
                cv2.putText(overlay, " ".join(text), origin, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(overlay, " ".join(text), origin, cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1, cv2.LINE_AA)

        return GroundTruthPreview(sample, cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
                                  cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), len(labels))
