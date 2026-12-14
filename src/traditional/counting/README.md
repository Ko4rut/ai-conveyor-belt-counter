# Traditional video tracking and counting

MorphologyService → InstanceSeparationService → ObjectDetector →
Traditional detection adapter → common ByteTracker → TrackedObject →
common TriggerZoneCounter → annotated MP4.

See [shared tracking](../../common/tracking/README.md) for configuration,
limitations, tests and the CLI. TraditionalTracker does not call YOLO inference.
Use original video frames in sequential order; create a fresh service run for
each video. Choose the zone coordinates for each camera and resolution. This
baseline intentionally does not filter false watershed regions.

```python
from configs.common.counting import CountingConfig
from src.traditional.counting import TraditionalCountingService

service = TraditionalCountingService(CountingConfig(
    line_y=1000, trigger_buffer=40, belt_divider=300
))
result = service.run("data/raw/videos/lemon_07.mp4", "outputs/traditional_07.mp4")
print(result.total, result.processing_fps)
```
The example zone is illustrative, not calibrated. Output is a prediction,
not ground truth. Compare against independently labeled crossing counts later.


## Preview, display options and camera

Existing positional video/output export still works. Use the following commands
from the repository root (zone coordinates are illustrative, adjust to source
resolution and conveyor layout).

**Show segmentation and counts only, without saving:**

```bash
python -m scripts.traditional.count_video data/raw/videos/lemon_07.mp4 --show --no-save --no-boxes --no-ids --show-masks --line-y 1000 --trigger-buffer 40 --belt-divider 300
```

**Preview and save simultaneously:**

```bash
python -m scripts.traditional.count_video data/raw/videos/lemon_07.mp4 outputs/traditional_07.mp4 --show --no-boxes --no-ids --show-masks --line-y 1000 --trigger-buffer 40 --belt-divider 300
```

**Local camera preview (example for a 640x480 camera):**

```bash
python -m scripts.traditional.count_video --camera 0 --show --no-save --no-boxes --no-ids --show-masks --line-y 240 --trigger-buffer 40 --belt-divider 320
```

Use `--output outputs/camera.mp4` instead of `--no-save` to record a camera session.
Press Q, Esc, close the window or Ctrl+C to stop. Preview requires a desktop
OpenCV HighGUI build. No output writer is created in preview-only mode.
A camera with unavailable FPS metadata uses nominal 30 FPS for recording.
Camera capture is synchronous and may drop or buffer frames at driver level;
preview means processing live, not guaranteed source-rate real-time. Saved
video uses the nominal source FPS and may play faster than wall-clock processing.
If a camera stops returning frames, the session ends; already processed frames
can still be saved.

| Option | Meaning |
| --- | --- |
| `--show` | Open preview window during processing |
| `--no-save` | Preview only; omit output path |
| `--no-boxes` | Hide tracked bounding boxes |
| `--no-ids` | Hide ID text |
| `--show-masks` | Color all positive Watershed instance labels, including untracked regions |
| `--show-centroids` | Draw true segmentation centroids for matched tracks |
| `--camera INDEX` | Local camera instead of video path |

Mask colors represent frame-local segmentation labels, not persistent track IDs.
No segmentation is repeated for visualization. Display flags do not change
the tracking/counting algorithm; counting continues to use tracked bbox centers.
The baseline's over-segmentation remains visible in mask mode.

Python API: `service.run(video_path, output_path=None, show=True, show_boxes=False,
show_ids=False, show_masks=True)`; pass an integer camera index instead of a path
for camera input. Returned output_path is None for preview only.
