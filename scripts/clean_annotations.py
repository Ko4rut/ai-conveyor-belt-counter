import argparse

from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation.annotation_cleaner import AnnotationCleaner


def main() -> None:
    parser = argparse.ArgumentParser(description="Review and clean exported annotations")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-review", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    cleaner = AnnotationCleaner(AnnotationConfig(), DatasetConfig())
    if args.prepare_review:
        cleaner.prepare_review()
    else:
        cleaner.apply()


if __name__ == "__main__":
    main()
