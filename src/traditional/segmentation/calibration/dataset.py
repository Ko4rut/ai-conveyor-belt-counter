import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from configs.dataset import DatasetConfig
from src.data.dataset.dataset_validator import DatasetValidator


@dataclass(frozen=True)
class AnnotatedImage:
    image_path: Path
    label_path: Path
    width: int
    height: int


def load_samples(dataset_root: Path, split: str) -> list[AnnotatedImage]:
    """Read manifest metadata, then return paths only for train or val.

    Reject cross-split video membership and inconsistent paths before any image
    or label is decoded. Test payloads are never opened here.
    """
    if split not in ("train", "val"):
        raise ValueError("Only train and val are available for calibration diagnostics")
    root = Path(dataset_root).resolve()
    result = []
    video_splits = {}
    seen_images, seen_labels = set(), set()
    required = {"split", "source_video", "image_path", "label_path", "width", "height"}
    with (root / "dataset_manifest.csv").open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Invalid dataset manifest")
        for row in reader:
            member = row["split"]
            video = row["source_video"].replace("\\", "/").split("/")[-1].casefold()
            if member not in ("train", "val", "test") or not video:
                raise ValueError("Invalid split or source video")
            if video_splits.setdefault(video, member) != member:
                raise ValueError(f"Video leakage: {video}")
            image = Path(row["image_path"].replace("\\", "/"))
            label = Path(row["label_path"].replace("\\", "/"))
            if (image.parent != Path("images") / member
                    or label.parent != Path("labels") / member
                    or label != Path("labels") / member / image.with_suffix(".txt").name):
                raise ValueError(f"Invalid split path: {image}, {label}")
            if image in seen_images or label in seen_labels:
                raise ValueError("Duplicate manifest sample")
            seen_images.add(image)
            seen_labels.add(label)
            if member != split:
                continue
            width, height = int(row["width"]), int(row["height"])
            if min(width, height) <= 0:
                raise ValueError("Invalid image dimensions")
            image, label = root / image, root / label
            if image.resolve() != image or label.resolve() != label:
                raise ValueError("Symlinks are not allowed in selected split")
            result.append(AnnotatedImage(image, label, width, height))
    if not result:
        raise ValueError(f"Empty {split} split")
    return sorted(result, key=lambda sample: str(sample.image_path))


def read_annotated_image(sample: AnnotatedImage) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize validated YOLO class-0 polygons into one semantic mask."""
    frame = cv2.imread(str(sample.image_path))
    if frame is None or frame.shape[:2] != (sample.height, sample.width):
        raise ValueError(f"Unreadable image or dimension mismatch: {sample.image_path}")
    DatasetValidator(DatasetConfig()).validate_label(sample.label_path)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    for line in sample.label_path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        points = np.asarray(line.split()[1:], dtype=float).reshape(-1, 2)
        points = np.rint(points * (sample.width, sample.height)).astype(np.int32)
        points = np.clip(points, (0, 0), (sample.width - 1, sample.height - 1)).astype(np.int32)
        # Fill separately: overlapping instances must form a union.
        cv2.fillPoly(mask, [points], 255)
    return frame, mask
