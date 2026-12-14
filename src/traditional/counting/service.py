import math
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2

from configs.common.counting import CountingConfig
from configs.common.tracking import ByteTrackConfig
from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.result import CountingResult
from src.common.video.raw_reader import RawVideoReader
from .tracker import TraditionalTracker
from .visualizer import TraditionalCountingVisualizer


class TraditionalCountingService:
    """Sequential full-video counting using shared ByteTrack and TriggerZoneCounter."""

    def __init__(self, config: CountingConfig,
                 tracking_config: ByteTrackConfig | None = None, *, tracker_factory=None):
        self.config = replace(config)
        self.tracking_config = tracking_config
        self._tracker_factory = tracker_factory

    def run(self, video_path: str | Path, output_path: str | Path) -> CountingResult:
        video_path = Path(video_path).resolve()
        output_path = Path(output_path).resolve()
        if not video_path.is_file():
            raise FileNotFoundError(video_path)
        if output_path == video_path:
            raise ValueError("Output must differ from input video")
        if output_path.suffix.lower() != ".mp4":
            raise ValueError("Output path must end with .mp4")
        if output_path.exists():
            raise FileExistsError(output_path)

        with RawVideoReader(video_path) as reader:
            meta = reader.read_metadata()
            w, h, fps = meta.width, meta.height, meta.fps
            config = self.config
            if not math.isfinite(fps) or fps <= 0 or min(w, h) <= 0:
                raise ValueError("Invalid video metadata")
            if not (0 <= config.line_y < h and config.trigger_buffer > 0
                    and config.line_y + config.trigger_buffer < h
                    and 0 < config.belt_divider < w):
                raise ValueError(f"Invalid counting zone for {w}x{h} frame")

            tracker = (self._tracker_factory() if self._tracker_factory is not None
                       else TraditionalTracker(self.tracking_config))
            counter = TriggerZoneCounter(config)
            visualizer = TraditionalCountingVisualizer()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            frames = 0
            with tempfile.TemporaryDirectory(prefix=".counting-", dir=output_path.parent) as temp:
                staged = Path(temp) / "counted.mp4"
                writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (w, h))
                start = perf_counter()
                try:
                    if not writer.isOpened():
                        raise RuntimeError("Cannot open MP4 video writer")
                    for frame in reader.iter_frames():
                        if frame.shape != (h, w, 3):
                            raise RuntimeError("Unexpected input frame size")
                        objects, _ = tracker.track(frame)
                        counter.update(objects)
                        writer.write(visualizer.render(frame, objects, counter))
                        frames += 1
                finally:
                    writer.release()
                elapsed = perf_counter() - start
                if frames == 0 or not staged.is_file() or staged.stat().st_size == 0:
                    raise RuntimeError("No video frames were exported")
                with RawVideoReader(staged) as check:
                    first = next(check.iter_frames(), None)
                    if first is None or first.shape != (h, w, 3):
                        raise RuntimeError("Exported video cannot be decoded")
                if output_path.exists():
                    raise FileExistsError(output_path)
                staged.rename(output_path)

        return CountingResult(video_path, output_path, counter.count_a, counter.count_b,
                              counter.total, frames, fps, elapsed,
                              frames / elapsed if elapsed > 0 else 0.0, False)
