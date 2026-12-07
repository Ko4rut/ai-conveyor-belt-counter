import argparse

from configs.dataset import DatasetConfig
from src.data.dataset_service import DatasetService


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare lemon segmentation dataset")
    parser.add_argument(
        "--validate-labels", action="store_true",
        help="Validate exported YOLO segmentation labels and generate data.yaml"
    )
    args = parser.parse_args()
    DatasetService(DatasetConfig()).run(validate_labels=args.validate_labels)


if __name__ == "__main__":
    main()
