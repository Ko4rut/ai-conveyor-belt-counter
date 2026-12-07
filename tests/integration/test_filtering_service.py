import csv
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pytest

from configs.filtering import FilteringConfig
from src.data.filtering_service import FilteringService
from src.data.filters.model import FilterResult


def write_metadata(path, frames):
    """Tạo CSV đầu vào cùng schema với ExtractionService."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "source_video", "frame_index", "timestamp_seconds",
            "image_path", "width", "height"
        ])
        writer.writeheader()
        writer.writerows(asdict(frame) for frame in frames)


def read_report(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


@pytest.fixture
def dataset(tmp_path, frame_factory, pattern_image):
    config = FilteringConfig(
        input_dir=tmp_path / "extracted" / "images",
        metadata_path=tmp_path / "extracted" / "frame_metadata.csv",
        output_dir=tmp_path / "filtered" / "images",
        similarity_image_size=(64, 48),
        blur_threshold=40.0,
        similarity_threshold=0.95
    )
    frames = [frame_factory(0), frame_factory(20), frame_factory(40),
              frame_factory(0, "b.mp4")]
    config.input_dir.mkdir(parents=True)
    images = [pattern_image, pattern_image.copy(),
              np.full_like(pattern_image, 128), pattern_image]
    for frame, image in zip(frames, images):
        assert cv2.imwrite(str(frame.image_path), image)
    # Cố ý đảo thứ tự CSV để kiểm tra service sắp xếp đúng.
    write_metadata(config.metadata_path, list(reversed(frames)))
    return config, frames


@pytest.mark.parametrize("blur, duplicate, expected_reasons", [
    (False, False, ["accepted", "accepted", "accepted", "accepted"]),
    (True, False, ["accepted", "accepted", "blurry", "accepted"]),
    (False, True, ["accepted", "duplicate", "accepted", "accepted"]),
    (True, True, ["accepted", "duplicate", "blurry", "accepted"]),
])
def test_filtering_pipeline_all_modes(dataset, blur, duplicate, expected_reasons):
    config, frames = dataset
    config.enable_blur_filter = blur
    config.enable_duplicate_filter = duplicate
    original = {frame.image_path: frame.image_path.read_bytes() for frame in frames}

    path = FilteringService(config).run()
    assert path == config.output_dir.parent / "filtering_report.csv"
    rows = read_report(path)
    assert len(rows) == 4
    assert [(row["source_video"], int(row["frame_index"])) for row in rows] == [
        (frame.source_video, frame.frame_index) for frame in frames
    ]
    assert [row["reason"] for row in rows] == expected_reasons
    assert rows[0]["reference_image"] == rows[3]["reference_image"] == ""
    assert rows[0]["similarity_score"] == rows[3]["similarity_score"] == ""
    assert float(rows[1]["similarity_score"]) == pytest.approx(1.0)
    assert rows[1]["reference_image"] == frames[0].image_path.as_posix()

    expected_paths = set()
    for row, frame, reason in zip(rows, frames, expected_reasons):
        assert Path(row["image_path"]) == frame.image_path
        assert float(row["timestamp_seconds"]) == pytest.approx(frame.timestamp_seconds)
        assert (int(row["width"]), int(row["height"])) == (64, 48)
        assert row["accepted"] == str(reason == "accepted")
        assert row["enable_blur_filter"] == str(blur)
        assert row["enable_duplicate_filter"] == str(duplicate)
        # Ảnh nguồn không bị thay đổi, kể cả khi bị loại.
        assert frame.image_path.read_bytes() == original[frame.image_path]
        if reason == "accepted":
            output = Path(row["output_path"])
            assert output == config.output_dir / frame.image_path.name
            assert output.read_bytes() == original[frame.image_path]
            expected_paths.add(output)
        else:
            assert row["output_path"] == ""
    assert set(config.output_dir.iterdir()) == expected_paths


def test_rerun_same_service_resets_reference(dataset):
    config, frames = dataset
    config.enable_duplicate_filter = True
    # Chỉ dùng một video để bắt lỗi reference còn sót từ lần chạy trước.
    write_metadata(config.metadata_path, frames[:2])
    service = FilteringService(config)
    first = read_report(service.run())
    second = read_report(service.run())
    assert second == first
    assert second[0]["reference_image"] == ""
    assert second[0]["accepted"] == "True"
    assert len(list(config.output_dir.iterdir())) == 1


def test_missing_metadata(dataset):
    config, _ = dataset
    config.metadata_path.unlink()
    with pytest.raises(FileNotFoundError, match="Metadata file not found"):
        FilteringService(config).run()


def test_empty_metadata(dataset):
    config, _ = dataset
    write_metadata(config.metadata_path, [])
    with pytest.raises(RuntimeError, match="No frame metadata found"):
        FilteringService(config).run()


def test_unreadable_image_stops_pipeline(dataset):
    config, frames = dataset
    frames[0].image_path.write_bytes(b"invalid image")
    with pytest.raises(RuntimeError, match="Cannot read image"):
        FilteringService(config).run()
    assert not config.output_dir.exists()


def test_stale_output_is_not_deleted(dataset):
    config, _ = dataset
    config.output_dir.mkdir(parents=True)
    stale = config.output_dir / "old.png"
    stale.write_bytes(b"old data")
    with pytest.raises(RuntimeError, match="stale images"):
        FilteringService(config).run()
    assert stale.read_bytes() == b"old data"


def test_input_and_output_must_differ(dataset):
    config, frames = dataset
    config.output_dir = config.input_dir
    original = frames[0].image_path.read_bytes()
    with pytest.raises(ValueError, match="Input and output directories must differ"):
        FilteringService(config).run()
    assert frames[0].image_path.read_bytes() == original


def test_duplicate_output_filenames_rejected(dataset):
    config, frames = dataset
    frame = frames[0]
    results = [FilterResult(frame, 100.0, True), FilterResult(frame, 100.0, True)]
    with pytest.raises(RuntimeError, match="Duplicate output filenames"):
        FilteringService(config).save_accepted_frames(results)
    assert not list(config.output_dir.iterdir())
