from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CountingResult:
    """Kết quả dự đoán; video_path là path hoặc camera index; output_path có thể None."""

    video_path: Path | int
    output_path: Path | None
    count_a: int
    count_b: int
    total: int
    frames_processed: int
    source_fps: float
    elapsed_seconds: float
    processing_fps: float
    stopped_early: bool
