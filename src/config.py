"""Environment settings and frame geometry."""
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


def project_path(value: str) -> Path:
    return ROOT / Path(value).expanduser()


@dataclass(frozen=True)
class Settings:
    video_path: str
    dataset_path: Path
    pretrained_model: str
    model_path: Path
    output_path: Path
    device: str
    epochs: int
    image_size: int
    batch_size: int
    confidence: float
    tracker: str
    line_y: int | None
    trigger_buffer: int
    lane_divider_ratio: float
    direction: str

    @classmethod
    def load(cls, env_file: Path | None = None):
        load_dotenv(env_file if env_file is not None else ROOT / '.env', override=False)
        line = os.getenv('COUNT_LINE_Y', '').strip()
        s = cls(
            video_path=os.getenv('VIDEO_PATH', 'assets/input.mp4'),
            dataset_path=project_path(os.getenv('DATASET_PATH', 'datasets/yolo/data.yaml')),
            pretrained_model=os.getenv('PRETRAINED_MODEL', 'yolov8n-seg.pt'),
            model_path=project_path(os.getenv('MODEL_PATH', 'models/best.pt')),
            output_path=project_path(os.getenv('OUTPUT_PATH', 'results/output.mp4')),
            device=os.getenv('DEVICE', 'cpu'),
            epochs=int(os.getenv('TRAIN_EPOCHS', '75')),
            image_size=int(os.getenv('IMAGE_SIZE', '640')),
            batch_size=int(os.getenv('BATCH_SIZE', '2')),
            confidence=float(os.getenv('CONFIDENCE_THRESHOLD', '0.3')),
            tracker=os.getenv('TRACKER_CONFIG', 'bytetrack.yaml'),
            line_y=int(line) if line else None,
            trigger_buffer=int(os.getenv('TRIGGER_BUFFER', '40')),
            lane_divider_ratio=float(os.getenv('LANE_DIVIDER_RATIO', '0.5')),
            direction=os.getenv('COUNT_DIRECTION', 'down').lower(),
        )
        if not 0 <= s.confidence <= 1 or not 0 < s.lane_divider_ratio < 1:
            raise ValueError('Invalid confidence or lane ratio')
        if s.trigger_buffer < 0 or s.direction not in {'up', 'down'}:
            raise ValueError('Invalid buffer or direction')
        if min(s.epochs, s.image_size, s.batch_size) <= 0:
            raise ValueError('Training parameters must be positive')
        return s

    def geometry(self, width: int, height: int) -> tuple[int, int]:
        line = self.line_y if self.line_y is not None else int(height * 0.65)
        divider = int(width * self.lane_divider_ratio)
        if not 0 < line < height or not 0 < divider < width:
            raise ValueError('Counting geometry outside frame; adjust .env')
        upstream = line if self.direction == 'down' else height - 1 - line
        if self.trigger_buffer > upstream:
            raise ValueError('TRIGGER_BUFFER exceeds upstream region')
        return line, divider
