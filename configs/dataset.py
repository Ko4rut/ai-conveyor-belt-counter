from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatasetConfig:
    """Cấu hình dataset YOLO segmentation."""

    report_path: Path = Path("data/filtered/filtering_report.csv")
    input_dir: Path = Path("data/filtered/images")
    output_dir: Path = Path("datasets/lemon")

    # Chia theo video nguồn, không chia ngẫu nhiên từng ảnh.
    train_videos: tuple[str, ...] = (
        "lemon_01.mp4", "lemon_02.mp4", "lemon_03.mp4",
        "lemon_05.mp4", "lemon_06.mp4"
    )
    val_videos: tuple[str, ...] = ("lemon_07.mp4",)
    test_videos: tuple[str, ...] = ("lemon_04.mp4",)

    class_names: tuple[str, ...] = ("lemon",)
