# Traditional video tracking and counting

MorphologyService → InstanceSeparationService → ObjectDetector →
Traditional detection adapter → common ByteTracker → TrackedObject →
common TriggerZoneCounter → annotated MP4.

See [shared tracking](../../common/tracking/README.md) for configuration,
limitations, tests and the CLI. TraditionalTracking does not call YOLO inference.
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
