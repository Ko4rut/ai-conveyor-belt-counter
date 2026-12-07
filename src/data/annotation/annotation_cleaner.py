import csv
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path

import cv2

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from .annotation_auditor import AnnotationAuditor, AuditIssue


class AnnotationCleaner:
    """Tạo danh sách review và áp dụng quyết định đã xác nhận của người dùng."""

    FIELDS = (
        "label_path", "line_number", "split", "severity", "codes",
        "raw_line", "preview", "action", "replacement"
    )
    REVIEW_WARNINGS = {"small_polygon", "duplicate_polygon", "consecutive_duplicate_points"}

    def __init__(self, config: AnnotationConfig, dataset_config: DatasetConfig):
        self.config = config
        self.dataset_config = dataset_config
        self.source = Path(config.export_dir).resolve()
        self.output = Path(config.cleaned_export_dir).resolve()
        self.review_dir = Path(config.audit_output_dir).resolve()
        self.review_path = self.review_dir / "cleaning_review.csv"
        roots = (self.source, self.output, self.review_dir,
                 Path(dataset_config.output_dir).resolve())
        for index, first in enumerate(roots):
            for second in roots[index + 1:]:
                if first == second or first in second.parents or second in first.parents:
                    raise ValueError("Cleaning source, output, review and dataset must not overlap")

    def collect_issues(self) -> dict[tuple[str, int], list[AuditIssue]]:
        """Quét lại nguồn để tránh sử dụng báo cáo cũ đã lỗi thời."""
        audit = AnnotationAuditor(self.config, self.dataset_config).audit()
        grouped = {}
        for issue in audit.issues:
            if issue.line_number is None:
                if issue.severity == "error" or issue.code == "empty_label":
                    raise ValueError(f"Resolve file-level issue first: {issue.code}: {issue.label_path}")
                continue
            if issue.severity != "error" and issue.code not in self.REVIEW_WARNINGS:
                continue
            label = Path(issue.label_path).resolve()
            relative = label.relative_to(self.source).as_posix()
            grouped.setdefault((relative, issue.line_number), []).append(issue)
        return grouped

    @staticmethod
    def make_preview(issue: AuditIssue, destination: Path) -> None:
        """Lưu vùng ảnh quanh polygon lỗi với khung đỏ, không sửa ảnh gốc."""
        if issue.xmin_px is None or not issue.image_path:
            return
        image = cv2.imread(issue.image_path)
        if image is None:
            raise RuntimeError(f"Cannot read preview image: {issue.image_path}")
        height, width = image.shape[:2]
        x0 = min(width - 1, max(0, round(issue.xmin_px)))
        y0 = min(height - 1, max(0, round(issue.ymin_px)))
        x1 = min(width - 1, max(0, round(issue.xmax_px)))
        y1 = min(height - 1, max(0, round(issue.ymax_px)))
        left, top = max(0, x0 - 100), max(0, y0 - 100)
        right, bottom = min(width, x1 + 101), min(height, y1 + 101)
        crop = image[top:bottom, left:right].copy()
        cv2.rectangle(crop, (max(0, x0-left-4), max(0, y0-top-4)),
                      (min(crop.shape[1]-1, x1-left+4),
                       min(crop.shape[0]-1, y1-top+4)), (0, 0, 255), 2)
        if not cv2.imwrite(str(destination), crop):
            raise RuntimeError(f"Cannot write review preview: {destination}")

    def prepare_review(self) -> Path:
        """Tạo CSV một dòng cho mỗi polygon cần review và ảnh crop tương ứng."""
        if self.review_path.exists() or self.review_path.is_symlink():
            raise FileExistsError(f"Review already exists; preserve or move it first: {self.review_path}")
        grouped = self.collect_issues()
        preview_dir = self.review_dir / "cleaning_previews"
        if preview_dir.is_symlink():
            raise ValueError("Symlink review preview directory")
        preview_dir.mkdir(parents=True, exist_ok=True)
        with self.review_path.open("x", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.FIELDS)
            writer.writeheader()
            for index, ((relative, number), issues) in enumerate(sorted(grouped.items()), 1):
                first = issues[0]
                is_error = any(issue.severity == "error" for issue in issues)
                preview = preview_dir / f"{index:03d}_{first.split}_line_{number}.png"
                self.make_preview(first, preview)
                writer.writerow({
                    "label_path": relative, "line_number": number, "split": first.split,
                    "severity": "error" if is_error else "warning",
                    "codes": ";".join(sorted({issue.code for issue in issues})),
                    "raw_line": first.raw_line,
                    "preview": preview.relative_to(self.review_dir).as_posix() if preview.is_file() else "",
                    "action": "" if is_error else "keep", "replacement": ""
                })
        print(f"Review: {self.review_path} ({len(grouped)} polygons)")
        print(f"Previews: {preview_dir}")
        return self.review_path

    def load_decisions(self, grouped) -> dict[tuple[str, int], tuple[str, str]]:
        """Chỉ chấp nhận quyết định khớp với nhãn nguồn hiện tại."""
        decisions = {}
        with self.review_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if not set(self.FIELDS).issubset(reader.fieldnames or []):
                raise ValueError("Invalid cleaning review schema")
            for row in reader:
                key = (row["label_path"], int(row["line_number"]))
                if key not in grouped or key in decisions:
                    raise ValueError(f"Unexpected or duplicate review entry: {key}")
                issues = grouped[key]
                if row["raw_line"] != issues[0].raw_line:
                    raise ValueError(f"Source annotation changed: {key}; regenerate review")
                action = row["action"].strip().lower()
                replacement = row["replacement"].strip()
                if action not in ("keep", "remove", "replace"):
                    raise ValueError(f"Review decision required: {key}")
                if action == "keep" and any(issue.severity == "error" for issue in issues):
                    raise ValueError(f"Invalid polygon cannot be kept: {key}")
                if action == "replace" and (not replacement or len(replacement.splitlines()) != 1):
                    raise ValueError(f"Replacement must contain one YOLO polygon: {key}")
                if action != "replace" and replacement:
                    raise ValueError(f"Unexpected replacement text: {key}")
                decisions[key] = (action, replacement)
        if set(decisions) != set(grouped):
            raise ValueError("Review is incomplete; regenerate review for the current source")
        return decisions

    def apply(self) -> Path:
        """Sao chép export, áp dụng quyết định và audit lại trước khi công bố."""
        if self.output.exists() or self.output.is_symlink():
            raise FileExistsError(f"Cleaned export already exists: {self.output}")
        grouped = self.collect_issues()
        decisions = self.load_decisions(grouped)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".annotation-cleaning-", dir=self.output.parent) as tmp:
            staging = Path(tmp) / "export"
            shutil.copytree(self.source, staging)
            by_file = {}
            for (relative, number), decision in decisions.items():
                by_file.setdefault(relative, {})[number] = decision
            for relative, changes in by_file.items():
                if all(action == "keep" for action, _ in changes.values()):
                    continue
                label = staging / relative
                lines = label.read_text(encoding="utf-8-sig").splitlines(keepends=True)
                cleaned = []
                for number, line in enumerate(lines, 1):
                    action, replacement = changes.get(number, ("keep", ""))
                    if action == "keep":
                        cleaned.append(line)
                    elif action == "replace":
                        cleaned.append(replacement + "\n")
                label.write_text("".join(cleaned), encoding="utf-8")
            # Không công bố output nếu còn lỗi hoặc phát sinh nhãn rỗng.
            audit = AnnotationAuditor(
                replace(self.config, export_dir=staging), self.dataset_config
            ).audit()
            if audit.error_count or any(row.empty_files for row in audit.summaries):
                raise ValueError("Cleaned export still contains invalid or empty annotations")
            # Lưu quyết định cùng export để truy xuất nguồn gốc.
            shutil.copy2(self.review_path, staging / "cleaning_review.csv")
            if self.output.exists():
                raise FileExistsError(f"Cleaned export already exists: {self.output}")
            staging.rename(self.output)
        removed = sum(action == "remove" for action, _ in decisions.values())
        replaced = sum(action == "replace" for action, _ in decisions.values())
        print(f"Cleaned export: {self.output}")
        print(f"Removed: {removed}; replaced: {replaced}")
        print(f"Remaining polygon rows: {sum(row.annotation_rows for row in audit.summaries)}")
        print(f"Remaining warnings: {sum(row.warnings for row in audit.summaries)}")
        return self.output
