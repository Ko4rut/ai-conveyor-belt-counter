import csv

import cv2
import pytest

from configs.dataset import DatasetConfig
from src.data.dataset_service import DatasetService


@pytest.fixture
def dataset(tmp_path, frame_factory, pattern_image):
    input_dir = tmp_path / "filtered" / "images"
    input_dir.mkdir(parents=True)
    cfg = DatasetConfig(
        report_path=tmp_path / "filtered" / "filtering_report.csv",
        input_dir=input_dir, output_dir=tmp_path / "dataset",
        train_videos=("a.mp4",), val_videos=("b.mp4",), test_videos=("c.mp4",)
    )
    fields = ["source_video", "frame_index", "timestamp_seconds", "accepted",
              "output_path", "width", "height"]
    rows = []
    for video, index, accepted in [
        ("c.mp4", 0, True), ("a.mp4", 20, True), ("a.mp4", 40, False),
        ("b.mp4", 0, True), ("a.mp4", 0, True)
    ]:
        frame = frame_factory(index, video)
        path = input_dir / frame.image_path.name
        if accepted:
            assert cv2.imwrite(str(path), pattern_image)
        rows.append({
            "source_video": video, "frame_index": index,
            "timestamp_seconds": frame.timestamp_seconds, "accepted": accepted,
            "output_path": str(path) if accepted else "", "width": 64, "height": 48
        })
    with cfg.report_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return cfg


def test_prepare_dataset(dataset):
    service = DatasetService(dataset)
    manifest = service.run()
    with manifest.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4
    assert [r["split"] for r in rows] == ["train", "train", "val", "test"]
    assert not list((dataset.output_dir / "labels").rglob("*.txt"))
    assert not (dataset.output_dir / "data.yaml").exists()
    for row in rows:
        image = dataset.output_dir / row["image_path"]
        assert image.read_bytes() == (dataset.input_dir / image.name).read_bytes()
        assert not (dataset.output_dir / row["label_path"]).exists()
    assert service.run() == manifest
    assert len(list((dataset.output_dir / "images").rglob("*.png"))) == 4


def test_missing_labels_block_yaml(dataset):
    with pytest.raises(FileNotFoundError, match="Missing annotations"):
        DatasetService(dataset).run(validate_labels=True)
    assert not (dataset.output_dir / "data.yaml").exists()


def test_valid_segmentation_labels_generate_yaml(dataset):
    service = DatasetService(dataset)
    service.run()
    for image in (dataset.output_dir / "images").rglob("*.png"):
        split = image.parent.name
        label = dataset.output_dir / "labels" / split / image.with_suffix(".txt").name
        label.write_text("0 0.1 0.1 0.8 0.1 0.8 0.8 0.1 0.8\n", encoding="utf-8")
    service.run(validate_labels=True)
    yaml = (dataset.output_dir / "data.yaml").read_text(encoding="utf-8")
    assert "train: images/train" in yaml
    assert '0: "lemon"' in yaml


@pytest.mark.parametrize("line", [
    "0 0.5 0.5 0.3 0.3",  # detection bbox, not polygon
    "1 0.1 0.1 0.8 0.1 0.8 0.8",  # unknown class
    "0 -0.1 0.1 0.8 0.1 0.8 0.8",  # out of range
    "0 0.1 0.1 0.2 0.2 0.3 0.3",  # collinear points
    "0 nan 0.1 0.8 0.1 0.8 0.8",
])
def test_invalid_segmentation_label(dataset, tmp_path, line):
    label = tmp_path / "bad.txt"
    label.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid segmentation label"):
        DatasetService(dataset).validator.validate_label(label)


def test_stale_output_is_preserved(dataset):
    service = DatasetService(dataset)
    service.run()
    stale = dataset.output_dir / "images" / "train" / "old.png"
    stale.write_bytes(b"keep me")
    with pytest.raises(RuntimeError, match="Unexpected files"):
        service.run()
    assert stale.read_bytes() == b"keep me"


def test_changed_source_does_not_overwrite_dataset(dataset):
    service = DatasetService(dataset)
    service.run()
    path = next((dataset.output_dir / "images" / "train").glob("*.png"))
    original = path.read_bytes()
    (dataset.input_dir / path.name).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="Existing dataset image differs"):
        service.run()
    assert path.read_bytes() == original
