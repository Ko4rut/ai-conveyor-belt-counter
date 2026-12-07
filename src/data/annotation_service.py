from pathlib import Path

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from .annotation.annotation_importer import AnnotationImporter
from .annotation.annotation_reporter import AnnotationReporter
from .dataset.dataset_builder import DatasetBuilder


class AnnotationService:
    """Điều phối kiểm tra, import nhãn và tạo cấu hình YOLO."""

    def __init__(self, config: AnnotationConfig, dataset_config: DatasetConfig):
        self.importer = AnnotationImporter(config, dataset_config)
        self.reporter = AnnotationReporter()
        self.builder = DatasetBuilder(dataset_config)

    def run(self, dry_run: bool = False) -> Path | None:
        matches = self.importer.plan()
        self.reporter.print_summary(matches)

        if dry_run:
            print("Dry run passed; no labels or reports were written.")
            return None

        root = self.importer.root
        for name in ("annotation_report.csv", "data.yaml"):
            if (root / name).is_symlink():
                raise ValueError(f"Symlink output file: {name}")

        self.importer.import_labels(matches)
        self.importer.validator.validate_labels([match.sample for match in matches])
        report = self.reporter.export_report(matches, root)
        yaml_path = self.builder.export_yaml()
        print(f"Annotation report: {report}")
        print(f"YOLO config: {yaml_path}")
        return report
