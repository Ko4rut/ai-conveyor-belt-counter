import argparse
from pathlib import Path

from configs.dataset import DatasetConfig
from src.yolo.training.dataset_package import DatasetPackage, sha256_file


def main():
    parser = argparse.ArgumentParser(description="Package validated lemon dataset for Colab")
    parser.add_argument("--output", type=Path, default=Path("datasets/lemon-baseline-v1.zip"))
    args = parser.parse_args()
    path = DatasetPackage.pack(DatasetConfig(), args.output)
    print(f"Archive: {path}")
    print(f"SHA256: {sha256_file(path)}")


if __name__ == "__main__":
    main()
