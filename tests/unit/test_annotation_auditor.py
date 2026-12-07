from pathlib import Path

import pytest

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation.annotation_auditor import AnnotationAuditor, AuditSummary


@pytest.mark.parametrize("line, expected", [
    ("0 0.7203703703703703 0.6963541666666667 0.7203703703703703 0.7036458333333333 0.7203703703703703 0.6963541666666667",
     "insufficient_unique_points"),
    ("0 0 0 0.5 0.5 1 1", "zero_area"),
    ("0 0 0 1 1", "invalid_coordinate_count"),
    ("0 0 0 1 0 1 1 0", "invalid_coordinate_count"),
    ("1 0 0 1 0 1 1", "invalid_class_id"),
    ("lemon 0 0 1 0 1 1", "invalid_class_id"),
    ("0 -0.1 0 1 0 1 1", "out_of_range_coordinate"),
    ("0 nan 0 1 0 1 1", "nonfinite_coordinate"),
    ("0 inf 0 1 0 1 1", "nonfinite_coordinate"),
    ("0 nope 0 1 0 1 1", "invalid_coordinate"),
])
def test_invalid_polygon(tmp_path, line, expected):
    label = tmp_path / "sample.txt"
    label.write_text(line, encoding="utf-8")
    auditor = AnnotationAuditor(AnnotationConfig(), DatasetConfig())
    summary = AuditSummary("train")
    issues = []
    auditor.audit_label("train", label, None, (1080, 1920), summary, issues)
    assert expected in {issue.code for issue in issues}
    assert all(issue.severity == "error" and issue.line_number == 1 for issue in issues)
    assert summary.annotation_rows == summary.invalid_rows == 1
    assert summary.valid_rows == 0


def test_closing_vertex_is_valid(tmp_path):
    label = tmp_path / "closed.txt"
    label.write_text("0 0 0 1 0 1 1 0 0\n", encoding="utf-8")
    auditor = AnnotationAuditor(AnnotationConfig(), DatasetConfig())
    summary = AuditSummary("train")
    issues = []
    auditor.audit_label("train", label, None, (1080, 1920), summary, issues)
    assert summary.valid_rows == 1
    assert not issues


def test_warning_only_and_line_numbers(tmp_path):
    label = tmp_path / "sample.txt"
    line = "0 0 0 0.001 0 0.001 0.001 0.001 0.001 0 0"
    label.write_text(line + "\n\n" + line, encoding="utf-8")
    auditor = AnnotationAuditor(AnnotationConfig(), DatasetConfig())
    summary = AuditSummary("val")
    issues = []
    auditor.audit_label("val", label, None, (1080, 1920), summary, issues)
    assert summary.valid_rows == 2
    assert summary.invalid_rows == 0
    assert all(issue.severity == "warning" for issue in issues)
    assert {issue.code for issue in issues} == {
        "small_polygon", "duplicate_polygon", "consecutive_duplicate_points"
    }
    duplicate = next(issue for issue in issues if issue.code == "duplicate_polygon")
    assert duplicate.line_number == 3
    assert duplicate.area_px == pytest.approx(1.0368)


def test_empty_label_requires_review(tmp_path):
    label = tmp_path / "empty.txt"
    label.write_text("\n", encoding="utf-8")
    auditor = AnnotationAuditor(AnnotationConfig(), DatasetConfig())
    summary = AuditSummary("test")
    issues = []
    auditor.audit_label("test", label, None, None, summary, issues)
    assert summary.empty_files == 1
    assert issues[0].code == "empty_label"
    assert issues[0].severity == "warning"
