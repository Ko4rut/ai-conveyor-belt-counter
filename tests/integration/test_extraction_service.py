import csv
from pathlib import Path

import cv2
import pytest

from configs.extraction import ExtractionConfig
from src.data.extraction_service import ExtractionService


def read_report(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def test_extract_all_videos(video_factory, tmp_path):
    first = video_factory("first.mp4", frame_count=30)
    video_factory("second.mp4", frame_count=60)
    (first.parent / "notes.txt").write_text("Not a video")
    config = ExtractionConfig(video_dir=first.parent,
                              output_dir=tmp_path / "extracted" / "images",
                              sampling_fps=3.0)
    service = ExtractionService(config)
    report = service.run()
    rows = read_report(report)

    # 30 FPS / 3 FPS = 10 frame giữa hai lần lấy mẫu.
    expected = {"first.mp4": [0, 10, 20],
                "second.mp4": [0, 10, 20, 30, 40, 50]}
    assert len(rows) == 9
    for name, indices in expected.items():
        assert [int(row["frame_index"]) for row in rows
                if row["source_video"] == name] == indices

    # Kiểm tra ảnh và CSV khớp nhau theo quan hệ một-một.
    paths = [Path(row["image_path"]) for row in rows]
    assert len(set(paths)) == 9
    assert set(paths) == set(config.output_dir.glob("*.jpg"))
    for row, path in zip(rows, paths):
        image = cv2.imread(str(path))
        assert image is not None
        assert image.shape[:2] == (int(row["height"]), int(row["width"]))
        index = int(row["frame_index"])
        assert float(row["timestamp_seconds"]) == pytest.approx(index / 30)
        assert image.mean() == pytest.approx((index * 5) % 200 + 20, abs=8)

    # Chạy lại cùng cấu hình không sinh thêm ảnh trùng tên.
    assert read_report(service.run()) == rows
    assert len(list(config.output_dir.glob("*.jpg"))) == 9


def test_extraction_continues_after_corrupt_video(video_factory, tmp_path, capsys):
    good = video_factory("z_good.mp4")
    (good.parent / "a_bad.mp4").write_bytes(b"not a valid video")
    config = ExtractionConfig(video_dir=good.parent,
                              output_dir=tmp_path / "extracted" / "images",
                              sampling_fps=3.0)
    rows = read_report(ExtractionService(config).run())
    assert len(rows) == 3
    assert all(row["source_video"] == "z_good.mp4" for row in rows)
    assert "[FAILED]" in capsys.readouterr().out


def test_extraction_empty_directory(tmp_path):
    config = ExtractionConfig(video_dir=tmp_path,
                              output_dir=tmp_path / "images")
    with pytest.raises(RuntimeError):
        ExtractionService(config).run()
