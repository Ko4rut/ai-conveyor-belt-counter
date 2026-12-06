import csv

import cv2
import pytest

from src.data.inspect_service import InspectService


def test_inspect_all_videos(video_factory, tmp_path):
    first = video_factory("first.mp4")
    video_factory("second.mp4", frame_count=60)
    (first.parent / "notes.txt").write_text("Not a video")
    report_dir = tmp_path / "inspection"
    report = InspectService(first.parent, report_dir).run()

    assert report == report_dir / "video_metadata.csv"
    with report.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert [row["filename"] for row in rows] == ["first.mp4", "second.mp4"]
    assert [int(row["frame_count"]) for row in rows] == [30, 60]
    for row in rows:
        assert row["status"] == "success"
        assert int(row["preview_count"]) == 3
        assert (int(row["width"]), int(row["height"])) == (64, 48)
        images = list((report_dir / "previews" / row["filename"][:-4]).glob("*.jpg"))
        assert len(images) == 3
        assert all(cv2.imread(str(path)) is not None for path in images)
    assert {p.name for p in (report_dir / "previews" / "first").glob("*.jpg")} == {
        "frame_000003.jpg", "frame_000014.jpg", "frame_000026.jpg"
    }


def test_inspection_continues_after_corrupt_video(video_factory, tmp_path):
    good = video_factory("z_good.mp4")
    (good.parent / "a_bad.mp4").write_bytes(b"not a valid video")
    report = InspectService(good.parent, tmp_path / "inspection").run()
    with report.open(encoding="utf-8-sig", newline="") as file:
        rows = {row["filename"]: row for row in csv.DictReader(file)}
    assert rows["a_bad.mp4"]["status"] == "failed"
    assert rows["a_bad.mp4"]["error"]
    assert rows["z_good.mp4"]["status"] == "success"


def test_inspection_empty_directory(tmp_path):
    with pytest.raises(RuntimeError):
        InspectService(tmp_path, tmp_path / "inspection").run()
