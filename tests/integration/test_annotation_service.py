import csv
from pathlib import Path

import cv2
import numpy as np
import pytest

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation_service import AnnotationService
from src.data.dataset.dataset_builder import DatasetBuilder
from src.data.dataset.dataset_splitter import DatasetSplitter


LABEL = "0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n"


@pytest.fixture
def annotation_dataset(tmp_path, frame_factory, pattern_image):
    dataset = DatasetConfig(
        input_dir=tmp_path / "extracted" / "images",
        report_path=tmp_path / "filtering_report.csv",
        output_dir=tmp_path / "lemon",
        train_videos=("a.mp4",), val_videos=("b.mp4",), test_videos=("c.mp4",)
    )
    dataset.input_dir.mkdir(parents=True)
    frames = [frame_factory(0, video) for video in ("a.mp4", "b.mp4", "c.mp4")]
    for frame in frames:
        assert cv2.imwrite(str(frame.image_path), pattern_image)

    samples = DatasetSplitter(dataset).split(frames)
    DatasetBuilder(dataset).build(samples)

    config = AnnotationConfig(export_dir=tmp_path / "roboflow-export")
    config.export_dir.mkdir()
    (config.export_dir / "data.yaml").write_text("nc: 1\nnames: ['lemon']\n", encoding="utf-8")
    for sample in samples:
        split = "valid" if sample.split == "val" else sample.split
        image_dir = config.export_dir / split / "images"
        label_dir = config.export_dir / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        name = sample.image_path.stem + "_png.rf.abcdef"
        (image_dir / (name + ".png")).write_bytes(sample.frame.image_path.read_bytes())
        (label_dir / (name + ".txt")).write_text(LABEL, encoding="utf-8")

    return config, dataset, samples


def assert_no_labels(dataset):
    assert not list((dataset.output_dir / "labels").rglob("*.txt"))
    assert not (dataset.output_dir / "data.yaml").exists()


def test_dry_run_does_not_write(annotation_dataset):
    config, dataset, _ = annotation_dataset
    assert AnnotationService(config, dataset).run(dry_run=True) is None
    assert_no_labels(dataset)
    assert not (dataset.output_dir / "annotation_report.csv").exists()


def test_import_and_rerun(annotation_dataset):
    config, dataset, samples = annotation_dataset
    service = AnnotationService(config, dataset)
    original = {sample.image_path: (dataset.output_dir / sample.image_path).read_bytes()
                for sample in samples}
    report = service.run()
    assert report == dataset.output_dir / "annotation_report.csv"
    assert (dataset.output_dir / "data.yaml").is_file()
    for sample in samples:
        assert (dataset.output_dir / sample.label_path).read_text(encoding="utf-8") == LABEL
        assert (dataset.output_dir / sample.image_path).read_bytes() == original[sample.image_path]
    assert service.run() == report
    with report.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 3
    assert {row["split"] for row in rows} == {"train", "val", "test"}
    assert all(row["status"] == "unchanged" and row["polygon_count"] == "1" for row in rows)


@pytest.mark.parametrize("failure, message", [
    ("missing_label", "Missing or orphan export labels"),
    ("wrong_class", "classes do not match"),
    ("changed_image", "Image content differs"),
    ("resized_image", "Image dimensions differ"),
    ("bad_polygon", "Invalid segmentation label"),
    ("empty_label", "Empty annotation"),
    ("wrong_split", "Split mismatch"),
])
def test_invalid_export_is_rejected_before_writing(annotation_dataset, failure, message):
    config, dataset, _ = annotation_dataset
    image = next((config.export_dir / "train" / "images").glob("*.png"))
    label = next((config.export_dir / "train" / "labels").glob("*.txt"))
    if failure == "missing_label":
        label.unlink()
    elif failure == "wrong_class":
        (config.export_dir / "data.yaml").write_text("nc: 1\nnames: ['orange']\n")
    elif failure == "changed_image":
        pixels = cv2.imread(str(image))
        assert cv2.imwrite(str(image), 255 - pixels)
    elif failure == "resized_image":
        assert cv2.imwrite(str(image), np.zeros((24, 32, 3), dtype=np.uint8))
    elif failure == "bad_polygon":
        label.write_text("0 0.1 0.1 0.8 0.8\n")
    elif failure == "empty_label":
        label.write_text("")
    elif failure == "wrong_split":
        image.rename(config.export_dir / "test" / "images" / image.name)
        label.rename(config.export_dir / "test" / "labels" / label.name)

    with pytest.raises((ValueError, RuntimeError), match=message):
        AnnotationService(config, dataset).run()
    assert_no_labels(dataset)


def test_existing_label_conflict_is_not_overwritten(annotation_dataset):
    config, dataset, samples = annotation_dataset
    path = dataset.output_dir / samples[-1].label_path
    path.write_text("existing manual annotation", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Existing label differs"):
        AnnotationService(config, dataset).run()
    assert path.read_text(encoding="utf-8") == "existing manual annotation"
    assert not (dataset.output_dir / samples[0].label_path).exists()
