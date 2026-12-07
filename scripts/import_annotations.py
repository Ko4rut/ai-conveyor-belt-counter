import argparse
from pathlib import Path

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation_service import AnnotationService


def main() -> None:
    parser = argparse.ArgumentParser(description="Import Roboflow segmentation annotations")
    parser.add_argument("--dry-run", action="store_true", help="Validate without writing labels")
    parser.add_argument("--allow-empty-labels", action="store_true",
                        help="Allow reviewed background-only images")
    parser.add_argument("--export-dir", type=Path, default=AnnotationConfig().export_dir,
                        help="Path to the original or reviewed cleaned export")
    args = parser.parse_args()
    config = AnnotationConfig(export_dir=args.export_dir,
                              allow_empty_labels=args.allow_empty_labels)
    AnnotationService(config, DatasetConfig()).run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
