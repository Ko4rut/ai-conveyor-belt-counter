import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import cv2

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from .annotation_importer import AnnotationImporter


@dataclass
class AuditIssue:
    """Một vấn đề phát hiện trong ảnh hoặc nhãn export."""

    split: str
    label_path: str
    image_path: str
    line_number: int | None
    severity: str
    code: str
    detail: str
    raw_line: str = ""
    unique_points: int | None = None
    area_px: float | None = None
    xmin_px: float | None = None
    ymin_px: float | None = None
    xmax_px: float | None = None
    ymax_px: float | None = None


@dataclass
class AuditSummary:
    split: str
    images: int = 0
    label_files: int = 0
    annotation_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    empty_files: int = 0
    errors: int = 0
    warnings: int = 0


@dataclass
class AuditResult:
    issues: list[AuditIssue]
    summaries: list[AuditSummary]

    @property
    def error_count(self) -> int:
        return sum(summary.errors for summary in self.summaries)


class AnnotationAuditor:
    """Khảo sát toàn bộ export mà không sửa ảnh hoặc nhãn."""

    def __init__(self, config: AnnotationConfig, dataset_config: DatasetConfig):
        self.config = config
        self.dataset_config = dataset_config
        self.export = Path(config.export_dir).resolve()
        self.output = Path(config.audit_output_dir).resolve()

    def audit_label(
        self, split: str, label: Path, image: Path | None,
        size: tuple[int, int] | None, summary: AuditSummary,
        issues: list[AuditIssue]
    ) -> None:
        """Kiểm tra từng dòng, tiếp tục khảo sát ngay cả khi gặp nhãn lỗi."""
        def add(severity, code, detail, number=None, raw="", **geometry):
            issues.append(AuditIssue(
                split, label.as_posix(), image.as_posix() if image else "",
                number, severity, code, detail, raw, **geometry
            ))

        try:
            lines = label.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeError) as exc:
            add("error", "unreadable_label", str(exc))
            return

        nonempty = [(i, line) for i, line in enumerate(lines, 1) if line.strip()]
        if not nonempty:
            summary.empty_files += 1
            add("warning", "empty_label", "Confirm this is a reviewed background-only image")
            return

        seen = {}
        for number, line in nonempty:
            summary.annotation_rows += 1
            errors = []
            warnings = []
            geometry = {}
            tokens = line.split()
            class_id = None

            try:
                class_id = int(tokens[0])
                if not 0 <= class_id < len(self.dataset_config.class_names):
                    raise ValueError
            except ValueError:
                errors.append(("invalid_class_id", "Class ID is not configured"))

            if len(tokens) < 7 or (len(tokens) - 1) % 2:
                errors.append(("invalid_coordinate_count", "Expected at least 3 x/y pairs"))
            else:
                try:
                    coords = [float(value) for value in tokens[1:]]
                except ValueError:
                    errors.append(("invalid_coordinate", "Coordinate is not numeric"))
                else:
                    if any(not math.isfinite(v) for v in coords):
                        errors.append(("nonfinite_coordinate", "NaN or infinity"))
                    elif any(not 0 <= v <= 1 for v in coords):
                        errors.append(("out_of_range_coordinate", "Coordinate outside [0, 1]"))
                    else:
                        points = list(zip(coords[::2], coords[1::2]))
                        unique = len(set(points))
                        # Dùng cùng công thức shoelace như DatasetValidator.
                        area = abs(sum(
                            x1 * y2 - x2 * y1
                            for (x1, y1), (x2, y2)
                            in zip(points, points[1:] + points[:1])
                        )) / 2
                        geometry["unique_points"] = unique
                        if size is not None:
                            width, height = size
                            geometry.update(
                                area_px=area * width * height,
                                xmin_px=min(coords[::2]) * width,
                                ymin_px=min(coords[1::2]) * height,
                                xmax_px=max(coords[::2]) * width,
                                ymax_px=max(coords[1::2]) * height
                            )

                        if unique < 3:
                            errors.append(("insufficient_unique_points", "Fewer than 3 distinct points"))
                        if area == 0:
                            errors.append(("zero_area", "Polygon has zero shoelace area"))
                        if not errors:
                            # Điểm cuối bằng điểm đầu là cách đóng polygon hợp lệ.
                            ring = points[:-1] if points[0] == points[-1] else points
                            if any(a == b for a, b in zip(ring, ring[1:])):
                                warnings.append(("consecutive_duplicate_points", "Repeated adjacent vertices"))
                            # Chỉ nhận diện trùng hoàn toàn theo cùng thứ tự điểm,
                            # bỏ qua điểm đóng vòng; không kết luận từ IoU.
                            key = (class_id, tuple(ring))
                            if key in seen:
                                warnings.append(("duplicate_polygon", f"Same polygon as line {seen[key]}"))
                            else:
                                seen[key] = number
                            if (size is not None and geometry["area_px"]
                                    < self.config.small_polygon_area_px):
                                warnings.append(("small_polygon", "Area below review threshold in pixels squared"))

            if errors:
                summary.invalid_rows += 1
            else:
                summary.valid_rows += 1
            for code, detail in errors:
                add("error", code, detail, number, line, **geometry)
            for code, detail in warnings:
                add("warning", code, detail, number, line, **geometry)

    def audit(self) -> AuditResult:
        if not self.export.is_dir():
            raise FileNotFoundError(f"Export directory not found: {self.export}")
        threshold = self.config.small_polygon_area_px
        if not math.isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid small polygon area threshold")

        issues = []
        summaries = []
        for split, folder in AnnotationImporter.EXPORT_SPLITS.items():
            summary = AuditSummary(split)
            summaries.append(summary)
            start = len(issues)
            image_dir = self.export / folder / "images"
            label_dir = self.export / folder / "labels"

            for directory in (image_dir, label_dir):
                if not directory.is_dir():
                    issues.append(AuditIssue(
                        split, "", "", None, "error", "missing_directory",
                        directory.as_posix()
                    ))

            images = sorted(p for p in image_dir.iterdir()
                            if p.is_file() and p.suffix.lower()
                            in AnnotationImporter.IMAGE_SUFFIXES) if image_dir.is_dir() else []
            labels = sorted(p for p in label_dir.glob("*.txt")
                            if p.is_file()) if label_dir.is_dir() else []
            summary.images = len(images)
            summary.label_files = len(labels)

            by_stem = {}
            for image in images:
                by_stem.setdefault(image.stem, []).append(image)

            for stem, group in by_stem.items():
                label = label_dir / (stem + ".txt")
                if len(group) != 1:
                    issues.append(AuditIssue(
                        split, label.as_posix(), "", None, "error",
                        "duplicate_image_stem", f"{len(group)} images share this label stem"
                    ))
                for image in group:
                    if not label.is_file():
                        issues.append(AuditIssue(
                            split, label.as_posix(), image.as_posix(), None, "error",
                            "missing_label", "Image has no corresponding label file"
                        ))

            for label in labels:
                candidates = by_stem.get(label.stem, [])
                image = candidates[0] if len(candidates) == 1 else None
                size = None
                if not candidates:
                    issues.append(AuditIssue(
                        split, label.as_posix(), "", None, "error",
                        "orphan_label", "Label has no corresponding image"
                    ))
                if image is not None:
                    pixels = cv2.imread(str(image))
                    if pixels is None:
                        issues.append(AuditIssue(
                            split, label.as_posix(), image.as_posix(), None, "error",
                            "unreadable_image", "OpenCV cannot decode the image"
                        ))
                    else:
                        height, width = pixels.shape[:2]
                        size = (width, height)
                # Vẫn đọc các nhãn mồ côi hoặc ảnh lỗi để không bỏ sót lỗi polygon.
                self.audit_label(split, label, image, size, summary, issues)

            if not images:
                issues.append(AuditIssue(
                    split, "", "", None, "error", "empty_split", "No images in split"
                ))
            summary.errors = sum(issue.severity == "error" for issue in issues[start:])
            summary.warnings = sum(issue.severity == "warning" for issue in issues[start:])

        return AuditResult(issues, summaries)

    def export_reports(self, result: AuditResult) -> tuple[Path, Path]:
        """Chỉ ghi báo cáo vào thư mục riêng, không sửa dataset."""
        target = Path(self.dataset_config.output_dir).resolve()
        for protected in (self.export, target):
            if (self.output == protected or protected in self.output.parents
                    or self.output in protected.parents):
                raise ValueError("Audit output must not overlap source or target dataset")

        self.output.mkdir(parents=True, exist_ok=True)
        issue_path = self.output / "annotation_audit.csv"
        summary_path = self.output / "annotation_audit_summary.csv"
        for path in (issue_path, summary_path):
            if path.is_symlink():
                raise ValueError(f"Symlink audit report: {path}")

        total = AuditSummary("total")
        for field in fields(AuditSummary):
            if field.name != "split":
                setattr(total, field.name, sum(
                    getattr(summary, field.name) for summary in result.summaries
                ))

        for path, schema, rows in (
            (issue_path, AuditIssue, result.issues),
            (summary_path, AuditSummary, [*result.summaries, total])
        ):
            with path.open("w", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[f.name for f in fields(schema)])
                writer.writeheader()
                writer.writerows(asdict(row) for row in rows)
        return issue_path, summary_path

    def run(self) -> AuditResult:
        result = self.audit()
        paths = self.export_reports(result)
        print("\nAnnotation Audit")
        for row in result.summaries:
            print(f"{row.split}: {row.images} images, {row.label_files} labels, "
                  f"{row.annotation_rows} rows, {row.invalid_rows} invalid rows, "
                  f"{row.errors} errors, {row.warnings} warnings")
        print(f"Total errors: {result.error_count}")
        print(f"Total warnings: {sum(row.warnings for row in result.summaries)}")
        print(f"Issues: {paths[0]}")
        print(f"Summary: {paths[1]}")
        return result
