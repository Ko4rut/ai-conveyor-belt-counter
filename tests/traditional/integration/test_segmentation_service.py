import csv

import cv2
import numpy as np
import pytest

from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import HSVCalibrationConfig
from src.traditional.segmentation.calibration_service import CalibrationService
from src.traditional.segmentation.segmentation_service import SegmentationService


def make_dataset(root, leak=False):
    rows = []
    for split in ("train", "val", "test"):
        image_path = f"images/{split}/{split}.png"
        label_path = f"labels/{split}/{split}.txt"
        rows.append(dict(split=split, source_video="train.mp4" if leak else f"{split}.mp4",
                         image_path=image_path, label_path=label_path, width=20, height=20))
    with (root / "dataset_manifest.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    # Deliberately do not create any val/test image or label.
    (root / "images/train").mkdir(parents=True)
    (root / "labels/train").mkdir(parents=True)
    hsv = np.zeros((20, 20, 3), np.uint8)
    hsv[:] = (0, 0, 40)
    hsv[5:15, 5:15] = (60, 200, 180)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    assert cv2.imwrite(str(root / rows[0]["image_path"]), bgr)
    (root / rows[0]["label_path"]).write_text(
        "0 0.25 0.25 0.70 0.25 0.70 0.70 0.25 0.70\n"
    )
    return bgr


def test_train_only_calibration_and_runtime(tmp_path):
    frame = make_dataset(tmp_path)
    result = CalibrationService(
        PreprocessingConfig(blur_kernel_size=1),
        HSVCalibrationConfig(lower_percentile=0, upper_percentile=100),
    ).fit(tmp_path)
    assert result.image_count == 1
    assert result.pixels.shape == (100, 3)
    assert result.config.lower_bound == result.config.upper_bound
    mask = SegmentationService.from_calibration(result).segment(frame)
    expected = np.zeros((20, 20), np.uint8)
    expected[5:15, 5:15] = 255
    np.testing.assert_array_equal(mask, expected)


def test_reject_video_leakage(tmp_path):
    make_dataset(tmp_path, leak=True)
    with pytest.raises(ValueError, match="Video leakage"):
        CalibrationService().fit(tmp_path)


def test_reject_missing_training_annotation(tmp_path):
    make_dataset(tmp_path)
    (tmp_path / "labels/train/train.txt").unlink()
    with pytest.raises(FileNotFoundError):
        CalibrationService().fit(tmp_path)
