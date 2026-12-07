import csv

import cv2
import pytest

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation.annotation_cleaner import AnnotationCleaner
from src.data.annotation.annotation_auditor import AnnotationAuditor


VALID = "0 0.1 0.1 0.8 0.1 0.8 0.8\n"
INVALID = "0 0.2 0.2 0.2 0.3 0.2 0.2\n"
SMALL = "0 0.1 0.1 0.101 0.1 0.101 0.101\n"


@pytest.fixture
def cleaner(tmp_path, pattern_image):
    cfg = AnnotationConfig(
        export_dir=tmp_path / "export",
        cleaned_export_dir=tmp_path / "cleaned",
        audit_output_dir=tmp_path / "audit"
    )
    for split in ("train", "valid", "test"):
        root = cfg.export_dir / split
        (root / "images").mkdir(parents=True)
        (root / "labels").mkdir()
        assert cv2.imwrite(str(root / "images" / "sample.png"), pattern_image)
        text = VALID + INVALID + SMALL if split == "train" else VALID
        (root / "labels" / "sample.txt").write_text(text, encoding="utf-8")
    return AnnotationCleaner(cfg, DatasetConfig(output_dir=tmp_path / "lemon"))


def edit_review(cleaner, action, replacement=""):
    with cleaner.review_path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        if row["severity"] == "error":
            row["action"] = action
            row["replacement"] = replacement
    with cleaner.review_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=cleaner.FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def test_review_groups_errors_and_does_not_remove_small_polygon(cleaner):
    path = cleaner.prepare_review()
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    error = next(r for r in rows if r["severity"] == "error")
    warning = next(r for r in rows if r["severity"] == "warning")
    assert error["line_number"] == "2"
    assert error["action"] == ""
    assert set(error["codes"].split(";")) == {"insufficient_unique_points", "zero_area"}
    assert warning["action"] == "keep"
    assert (cleaner.review_dir / error["preview"]).is_file()
    assert not cleaner.output.exists()


def test_unreviewed_error_blocks_cleaning(cleaner):
    cleaner.prepare_review()
    with pytest.raises(ValueError, match="Review decision required"):
        cleaner.apply()
    assert not cleaner.output.exists()


def test_remove_only_confirmed_invalid_polygon(cleaner):
    cleaner.prepare_review()
    edit_review(cleaner, "remove")
    original = {p.relative_to(cleaner.source): p.read_bytes()
                for p in cleaner.source.rglob("*") if p.is_file()}
    output = cleaner.apply()
    assert (output / "train/labels/sample.txt").read_text() == VALID + SMALL
    assert (output / "test/labels/sample.txt").read_text() == VALID
    assert all((cleaner.source / p).read_bytes() == data for p, data in original.items())
    assert (output / "train/images/sample.png").read_bytes() == original[
        next(p for p in original if p.as_posix() == "train/images/sample.png")
    ]
    assert (output / "cleaning_review.csv").exists()
    with pytest.raises(FileExistsError):
        cleaner.apply()


def test_replace_polygon_and_preserve_count(cleaner):
    cleaner.prepare_review()
    edit_review(cleaner, "replace", VALID.strip())
    output = cleaner.apply()
    assert (output / "train/labels/sample.txt").read_text() == VALID + VALID + SMALL


def test_invalid_replacement_is_not_published(cleaner):
    cleaner.prepare_review()
    edit_review(cleaner, "replace", INVALID.strip())
    with pytest.raises(ValueError, match="still contains invalid"):
        cleaner.apply()
    assert not cleaner.output.exists()


def test_changed_source_requires_new_review(cleaner):
    cleaner.prepare_review()
    edit_review(cleaner, "remove")
    label = cleaner.source / "train/labels/sample.txt"
    label.write_text(VALID + INVALID.replace("0.2", "0.4") + SMALL)
    with pytest.raises(ValueError, match="Source annotation changed"):
        cleaner.apply()
    assert not cleaner.output.exists()


def test_review_not_overwritten(cleaner):
    cleaner.prepare_review()
    with pytest.raises(FileExistsError):
        cleaner.prepare_review()
