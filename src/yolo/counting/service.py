import math
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import cv2

from configs.common.counting import CountingConfig
from src.yolo.training.model_loader import ModelLoader
from src.common.counting.counter import TriggerZoneCounter
from .tracker import ObjectTracker
from .visualizer import CountingVisualizer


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


class CountingService:
    """Điều phối tracking, counting, visualization và xuất video."""

    def __init__(self, config: CountingConfig, weights: str | Path,
                 device: str | int = "cpu", imgsz: int = 640,
                 conf: float = 0.3, iou: float = 0.7):
        self.config = replace(config)
        self.weights = Path(weights)
        self.device = device
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou

    def _validate_zone(self, width: int, height: int) -> None:
        config = self.config
        if not (0 <= config.line_y < height and config.trigger_buffer > 0
                and config.line_y + config.trigger_buffer < height
                and 0 < config.belt_divider < width):
            raise ValueError(f"Invalid counting zone for {width}x{height} frame: {config}")

    def run(self, video_path: str | Path, output_path: str | Path,
            show: bool = False) -> CountingResult:
        video_path = Path(video_path).resolve()
        output_path = Path(output_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        if not self.weights.is_file():
            raise FileNotFoundError(self.weights)
        if output_path == video_path:
            raise ValueError("Output must differ from input video")
        if output_path.suffix.lower() != ".mp4":
            raise ValueError("Output path must end with .mp4")
        if output_path.exists():
            raise FileExistsError(output_path)

        cap = cv2.VideoCapture(str(video_path))
        writer = None
        window = "Lemon Counting"
        window_opened = False
        frames = 0
        stopped_early = False

        try:
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video: {video_path}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
                raise ValueError("Invalid video metadata")
            self._validate_zone(width, height)

            # Mỗi lần run dùng model/tracker/counter mới để không lẫn ID giữa video.
            model = ModelLoader.load(self.weights)
            tracker = ObjectTracker(model=model, imgsz=self.imgsz, conf=self.conf,
                                    iou=self.iou, device=self.device)
            counter = TriggerZoneCounter(self.config)
            visualizer = CountingVisualizer()

            output_path.parent.mkdir(parents=True, exist_ok=True)
            # Chỉ xuất file chính thức sau khi writer đã đóng thành công.
            with tempfile.TemporaryDirectory(prefix=".counting-", dir=output_path.parent) as temp:
                staged = Path(temp) / "counted.mp4"
                writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (width, height))
                try:
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open MP4 video writer")
                    if show:
                        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                        window_opened = True
                        scale = min(1.0, 960 / width, 768 / height)
                        cv2.resizeWindow(window, max(1, int(width * scale)),
                                         max(1, int(height * scale)))
                    start = perf_counter()
                    while True:
                        success, frame = cap.read()
                        if not success:
                            break
                        if frame.shape[:2] != (height, width):
                            raise RuntimeError("Unexpected input frame size")

                        objects, result = tracker.track(frame)
                        counter.update(objects)
                        rendered = visualizer.render(frame, result, counter)
                        if rendered.shape != frame.shape or rendered.dtype != frame.dtype:
                            raise RuntimeError("Unexpected rendered frame format")
                        writer.write(rendered)
                        frames += 1

                        if show:
                            cv2.imshow(window, rendered)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                stopped_early = True
                                break
                finally:
                    writer.release()
                    writer = None

                elapsed = perf_counter() - start
                if frames == 0 or not staged.is_file() or staged.stat().st_size == 0:
                    raise RuntimeError("No video frames were exported")
                # Kiểm tra video đầu ra có thể đọc được trước khi công bố.
                check = cv2.VideoCapture(str(staged))
                try:
                    ok, first = check.read()
                    if not ok or first.shape[:2] != (height, width):
                        raise RuntimeError("Exported video cannot be decoded")
                finally:
                    check.release()
                if output_path.exists():
                    raise FileExistsError(output_path)
                staged.rename(output_path)

            return CountingResult(
                video_path=video_path, output_path=output_path,
                count_a=counter.count_a, count_b=counter.count_b, total=counter.total,
                frames_processed=frames, source_fps=fps, elapsed_seconds=elapsed,
                processing_fps=frames / elapsed if elapsed > 0 else 0.0,
                stopped_early=stopped_early
            )
        finally:
            if writer is not None:
                writer.release()
            cap.release()
            if window_opened:
                cv2.destroyWindow(window)
