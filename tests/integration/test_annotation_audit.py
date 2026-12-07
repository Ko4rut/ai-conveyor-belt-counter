import csv

import cv2
import pytest

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation.annotation_auditor import AnnotationAuditor


@pytest.fixture
def export(tmp_path, pattern_image):
    config = AnnotationConfig(export_dir=tmp_path / "export",
                              audit_output_dir=tmp_path / "audit")
    dataset = DatasetConfig(output_dir=tmp_path / "lemon")
    for split in ("train", "valid", "test"):
        root = config.export_dir / split
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        assert cv2.imwrite(str(root / "images" / "sample.png"), pattern_image)
        (root / "labels" / "sample.txt").write_text("0 0 0 1 0 1 1\n", encoding="utf-8")
    return config, dataset


def test_audit_all_splits_and_preserve_sources(export):
    config, dataset = export
    (config.export_dir / "train" / "labels" / "sample.txt").write_text(
        "0 0 0 0 1 0 0\n0 0 0 1 0 1 1\n", encoding="utf-8")
    (config.export_dir / "valid" / "labels" / "sample.txt").write_text(
        "9 0 0 1 0 1 1\n", encoding="utf-8")
    original = {p: p.read_bytes() for p in config.export_dir.rglob("*") if p.is_file()}
    result = AnnotationAuditor(config, dataset).run()
    assert result.error_count == 3
    assert [r.invalid_rows for r in result.summaries] == [1, 1, 0]
    assert [r.valid_rows for r in result.summaries] == [1, 0, 1]
    with (config.audit_output_dir / "annotation_audit.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        rows = list(csv.DictReader(file))
    assert {row["split"] for row in rows} == {"train", "val"}
    assert all(row["line_number"] == "1" for row in rows)
    with (config.audit_output_dir / "annotation_audit_summary.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        totals = list(csv.DictReader(file))[-1]
    assert totals["split"] == "total"
    assert totals["annotation_rows"] == "4"
    assert totals["invalid_rows"] == "2"
    assert all(p.read_bytes() == content for p, content in original.items())
    assert not dataset.output_dir.exists()


def test_missing_and_orphan_labels_are_reported(export):
    config, dataset = export
    root = config.export_dir / "test" / "labels"
    (root / "sample.txt").rename(root / "orphan.txt")
    result = AnnotationAuditor(config, dataset).run()
    assert {issue.code for issue in result.issues} == {"missing_label", "orphan_label"}


def test_clean_export_has_empty_issue_report(export):
    config, dataset = export
    result = AnnotationAuditor(config, dataset).run()
    assert result.error_count == 0
    assert not result.issues
    with (config.audit_output_dir / "annotation_audit.csv").open(
        encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.DictReader(file)
        assert list(reader) == []
        assert "code" in reader.fieldnames


def test_output_cannot_overlap_source(export):
    config, dataset = export
    config.audit_output_dir = config.export_dir / "audit"
    with pytest.raises(ValueError, match="must not overlap"):
        AnnotationAuditor(config, dataset).run()
    assert not config.audit_output_dir.exists()
