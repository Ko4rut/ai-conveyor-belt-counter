import math
import tempfile
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import cv2

from configs.common.counting import CountingConfig
from configs.common.tracking import ByteTrackConfig
from configs.traditional.instance_separation import WatershedConfig
from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.common.counting.counter import TriggerZoneCounter
from src.common.counting.result import CountingResult
from src.common.video.raw_reader import RawVideoReader
from src.traditional.instance_separation import InstanceSeparationService, WatershedSegmentor
from src.traditional.instance_separation.component_h_maxima import ComponentHMaximaMarkerExtractor
from src.traditional.instance_separation.marker_suppressor import MarkerSuppressor
from .tracker import TraditionalTracker
from .visualizer import TraditionalCountingVisualizer


@contextmanager
def _open_source(source: Path | int):
    if isinstance(source, Path):
        with RawVideoReader(source) as reader:
            meta = reader.read_metadata()
            yield reader.iter_frames(), meta.width, meta.height, meta.fps
        return

    capture = cv2.VideoCapture(source)
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open camera: {source}")
        ok, first = capture.read()
        if not ok or first is None or first.ndim != 3:
            raise RuntimeError(f"Cannot read camera: {source}")
        h, w = first.shape[:2]
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0  # Nominal recording FPS when camera does not report it.

        def frames():
            yield first
            while True:
                ok, frame = capture.read()
                if not ok:
                    return
                yield frame

        yield frames(), w, h, fps
    finally:
        capture.release()


class TraditionalCountingService:
    """Sequential video/camera counting; preview and export are independent."""

    def __init__(self, config: CountingConfig,
                 tracking_config: ByteTrackConfig | None = None, *, tracker_factory=None,
                 marker_suppression_config: MarkerSuppressionConfig | None = None,
                 h_maxima_backend: str = "full-frame",
                 watershed_method: str = "full-frame"):
        self.config = replace(config)
        self.tracking_config = tracking_config
        self._tracker_factory = tracker_factory
        self.marker_suppression_config = marker_suppression_config
        if h_maxima_backend not in ("full-frame", "component-crop"):
            raise ValueError("Unknown H-maxima backend")
        if h_maxima_backend == "component-crop" and marker_suppression_config is None:
            raise ValueError("Component-crop backend requires marker_suppression_config")
        self.h_maxima_backend = h_maxima_backend
        self.watershed_config = WatershedConfig(method=watershed_method)
        if tracker_factory is not None and watershed_method != "full-frame":
            raise ValueError("Specify either tracker_factory or a non-default watershed method")
        if tracker_factory is not None and marker_suppression_config is not None:
            raise ValueError("Specify either tracker_factory or marker_suppression_config")

    def _create_tracker(self):
        if self._tracker_factory is not None:
            return self._tracker_factory()
        if self.marker_suppression_config is None:
            extractor = None
        else:
            extractor = (ComponentHMaximaMarkerExtractor(self.marker_suppression_config)
                         if self.h_maxima_backend == "component-crop"
                         else MarkerSuppressor(self.marker_suppression_config))
        separator = InstanceSeparationService(
            marker_extractor=extractor,
            watershed_segmentor=WatershedSegmentor(self.watershed_config))
        return TraditionalTracker(self.tracking_config, separator=separator)

    def run(self, video_path: str | Path | int, output_path: str | Path | None = None,
            *, show: bool = False, show_boxes: bool = True, show_ids: bool = True,
            show_masks: bool = False, show_centroids: bool = False) -> CountingResult:
        if type(video_path) is int:
            if video_path < 0:
                raise ValueError("Camera index must be nonnegative")
            source = video_path
        else:
            source = Path(video_path).resolve()
            if not source.is_file():
                raise FileNotFoundError(source)
        output = Path(output_path).resolve() if output_path is not None else None
        if output is None and not show:
            raise ValueError("Enable preview or provide an output path")
        if output is not None:
            if output == source:
                raise ValueError("Output must differ from input video")
            if output.suffix.lower() != ".mp4":
                raise ValueError("Output path must end with .mp4")
            if output.exists():
                raise FileExistsError(output)

        with _open_source(source) as (source_frames, w, h, fps):
            config = self.config
            if not math.isfinite(fps) or fps <= 0 or min(w, h) <= 0:
                raise ValueError("Invalid video metadata")
            if not (0 <= config.line_y < h and config.trigger_buffer > 0
                    and config.line_y + config.trigger_buffer < h
                    and 0 < config.belt_divider < w):
                raise ValueError(f"Invalid counting zone for {w}x{h} frame")
            tracker = self._create_tracker()
            counter = TriggerZoneCounter(config)
            visualizer = TraditionalCountingVisualizer(
                show_boxes=show_boxes, show_ids=show_ids,
                show_masks=show_masks, show_centroids=show_centroids,
            )
            frames = 0
            stopped_early = False
            window = "Traditional Counting"
            window_opened = False
            writer = None
            staged = None
            with ExitStack() as stack:
                if output is not None:
                    output.parent.mkdir(parents=True, exist_ok=True)
                    temp = stack.enter_context(tempfile.TemporaryDirectory(
                        prefix=".counting-", dir=output.parent))
                    staged = Path(temp) / "counted.mp4"
                try:
                    if staged is not None:
                        writer = cv2.VideoWriter(str(staged), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, (w, h))
                        if not writer.isOpened():
                            raise RuntimeError("Cannot open MP4 video writer")
                    if show:
                        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
                        window_opened = True
                        scale = min(1.0, 960 / w, 768 / h)
                        cv2.resizeWindow(window, max(1, int(w * scale)), max(1, int(h * scale)))
                    start = perf_counter()
                    try:
                        for frame in source_frames:
                            if frame.shape != (h, w, 3):
                                raise RuntimeError("Unexpected input frame size")
                            labels, centroids = None, None
                            if show_masks or show_centroids:
                                result = tracker.track_frame(frame)
                                objects = result.objects
                                labels, centroids = result.instance_labels, result.centroids
                            else:
                                objects, _ = tracker.track(frame)
                            counter.update(objects)
                            rendered = visualizer.render(
                                frame, objects, counter, instance_labels=labels,
                                centroids=centroids)
                            if writer is not None:
                                writer.write(rendered)
                            frames += 1
                            if show:
                                cv2.imshow(window, rendered)
                                key = cv2.waitKey(1) & 0xFF
                                if key in (ord("q"), 27):
                                    stopped_early = True
                                    break
                                try:
                                    visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE)
                                except cv2.error:
                                    visible = 0
                                if visible < 1:
                                    stopped_early = True
                                    break
                    except KeyboardInterrupt:
                        stopped_early = True
                    elapsed = perf_counter() - start
                finally:
                    if writer is not None:
                        writer.release()
                    if window_opened:
                        try:
                            cv2.destroyWindow(window)
                        except cv2.error:
                            pass
                if frames == 0:
                    raise RuntimeError("No frames were processed")
                if isinstance(source, int):
                    # A camera has no natural EOF; read failure or user stop ends the session.
                    stopped_early = True
                if staged is not None:
                    if not staged.is_file() or staged.stat().st_size == 0:
                        raise RuntimeError("No video frames were exported")
                    with RawVideoReader(staged) as check:
                        first = next(check.iter_frames(), None)
                        if first is None or first.shape != (h, w, 3):
                            raise RuntimeError("Exported video cannot be decoded")
                    if output.exists():
                        raise FileExistsError(output)
                    staged.rename(output)

        return CountingResult(source, output, counter.count_a, counter.count_b,
                              counter.total, frames, fps, elapsed,
                              frames / elapsed if elapsed > 0 else 0.0, stopped_early)
