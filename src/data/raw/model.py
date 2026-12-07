from dataclasses import dataclass
from pathlib import Path

@dataclass
class VideoMetadata:
    filename: str
    path: Path
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0