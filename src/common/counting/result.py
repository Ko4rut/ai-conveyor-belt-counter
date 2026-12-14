from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CountingResult:
    """Kết quả dự đoán của một video, chưa phải ground truth."""

    video_path: Path
    output_path: Path
    count_a: int
    count_b: int
    total: int
    frames_processed: int
    source_fps: float
    elapsed_seconds: float
    processing_fps: float
    stopped_early: bool
