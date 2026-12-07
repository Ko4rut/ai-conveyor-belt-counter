import csv

from configs.filtering import FilteringConfig
from src.data.filters.filter_reporter import FilterReporter
from src.data.filters.model import FilterResult


def test_export_report_preserves_fields(tmp_path, frame_factory):
    config = FilteringConfig(output_dir=tmp_path / "filtered" / "images",
                             enable_duplicate_filter=True)
    reporter = FilterReporter(config)
    first = frame_factory()
    second = frame_factory(20)
    output = config.output_dir / first.image_path.name
    results = [
        FilterResult(frame=first, blur_score=120.5, accepted=True,
                     reason="accepted", output_path=output),
        FilterResult(frame=second, blur_score=80.0, accepted=False,
                     reason="duplicate", similarity_score=1.0,
                     reference_image=first.image_path)
    ]

    path = reporter.export_report(results)
    assert path == config.output_dir.parent / "filtering_report.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert set(rows[0]) == {
        "source_video", "frame_index", "timestamp_seconds", "image_path",
        "width", "height", "blur_score", "blur_threshold",
        "similarity_score", "similarity_threshold", "reference_image",
        "enable_blur_filter", "enable_duplicate_filter", "accepted",
        "reason", "output_path"
    }
    assert rows[0]["source_video"] == first.source_video
    assert rows[0]["frame_index"] == "0"
    assert rows[0]["blur_score"] == "120.5"
    assert rows[0]["accepted"] == "True"
    assert rows[0]["output_path"] == output.as_posix()
    assert rows[0]["similarity_score"] == rows[0]["reference_image"] == ""
    assert rows[1]["accepted"] == "False"
    assert rows[1]["reason"] == "duplicate"
    assert rows[1]["similarity_score"] == "1.0"
    assert rows[1]["reference_image"] == first.image_path.as_posix()
    assert rows[1]["output_path"] == ""
    assert rows[1]["enable_duplicate_filter"] == "True"


def test_summary_counts(tmp_path, frame_factory, capsys):
    reporter = FilterReporter(FilteringConfig(output_dir=tmp_path / "images"))
    results = [
        FilterResult(frame_factory(), 100.0, True, reason="accepted"),
        FilterResult(frame_factory(20), 0.0, False, reason="blurry"),
        FilterResult(frame_factory(40), 100.0, False, reason="duplicate"),
    ]
    reporter.print_summary(results)
    summary = capsys.readouterr().out
    assert "Total evaluated frames: 3" in summary
    assert "Accepted frames: 1" in summary
    assert "Rejected frames: 2" in summary
    assert "Rejected blurry: 1" in summary
    assert "Rejected duplicates: 1" in summary
    assert "Acceptance rate: 33.33%" in summary


def test_empty_summary_and_report(tmp_path, capsys):
    reporter = FilterReporter(FilteringConfig(output_dir=tmp_path / "images"))
    reporter.print_summary([])
    assert "Acceptance rate: 0.00%" in capsys.readouterr().out
    path = reporter.export_report([])
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        assert list(reader) == []
        assert "accepted" in reader.fieldnames
