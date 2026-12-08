from dataclasses import replace
from zipfile import ZipFile

import cv2
import pytest
import yaml

from configs.dataset import DatasetConfig
from configs.yolo.training import TrainingConfig
from src.data.dataset.dataset_builder import DatasetBuilder
from src.data.dataset.dataset_splitter import DatasetSplitter
from src.yolo.training.dataset_package import DatasetPackage, sha256_file
from src.yolo.training.evaluator import ModelEvaluator


@pytest.fixture
def dataset(tmp_path, frame_factory, pattern_image):
    config = DatasetConfig(
        input_dir=tmp_path / "extracted/images",
        output_dir=tmp_path / "lemon",
        report_path=tmp_path / "report.csv",
        train_videos=("a.mp4",), val_videos=("b.mp4",), test_videos=("c.mp4",)
    )
    config.input_dir.mkdir(parents=True)
    frames = [frame_factory(0, name) for name in ("a.mp4", "b.mp4", "c.mp4")]
    for frame in frames:
        assert cv2.imwrite(str(frame.image_path), pattern_image)
    samples = DatasetSplitter(config).split(frames)
    DatasetBuilder(config).build(samples)
    for sample in samples:
        (config.output_dir / sample.label_path).write_text("0 0.1 0.1 0.8 0.1 0.8 0.8\n")
    return config


def test_portable_roundtrip(dataset, tmp_path):
    archive = DatasetPackage.pack(dataset, tmp_path / "dataset.zip")
    assert len(sha256_file(archive)) == 64
    with ZipFile(archive) as z:
        assert "data.yaml" not in z.namelist()
        assert "dataset_manifest.csv" in z.namelist()
    config = replace(dataset, output_dir=tmp_path / "runtime" / "lemon")
    data = DatasetPackage.unpack(archive, config)
    assert yaml.safe_load(data.read_text())["path"] == config.output_dir.as_posix()
    assert DatasetPackage.validate(config)[1] == {"train": 1, "val": 1, "test": 1}
    with pytest.raises(FileExistsError):
        DatasetPackage.unpack(archive, config)


def test_reject_unsafe_archive(dataset, tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as z:
        z.writestr("../outside.txt", "unsafe")
    config = replace(dataset, output_dir=tmp_path / "runtime")
    with pytest.raises(ValueError, match="Unsafe archive"):
        DatasetPackage.unpack(archive, config)
    assert not config.output_dir.exists()


def test_missing_label_blocks_package(dataset, tmp_path):
    next((dataset.output_dir / "labels/train").glob("*.txt")).unlink()
    with pytest.raises(FileNotFoundError):
        DatasetPackage.pack(dataset, tmp_path / "dataset.zip")


def test_training_config():
    assert TrainingConfig().model.endswith("-seg.pt")
    with pytest.raises(ValueError):
        TrainingConfig(imgsz=641)


def test_test_requires_explicit_confirmation(tmp_path):
    with pytest.raises(ValueError, match="Confirm final test"):
        ModelEvaluator().run(tmp_path, tmp_path / "data.yaml", "hash", split="test")
