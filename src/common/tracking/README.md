# Shared ByteTrack baseline

YOLO runs predict (not model.track), then passes real scores and XYXY boxes to
ByteTracker. Traditional CV passes its existing instance boxes using score 1.0
and class 0; this score is a compatibility convention, not calibrated
confidence. No masks or model weights are required for the traditional tracker.
The common implementation invokes Ultralytics BYTETracker directly, so the
Ultralytics package and its tracking dependencies are still required.

Both paths return the existing common TrackedObject and use TriggerZoneCounter.
YOLO Results retain masks selected by the original detection indices and carry
the tracked boxes for existing visualization. No change to the frozen
Traditional foreground, marker, watershed or object detector.

The tracker accepts consecutive uint8 BGR frames in original pixel coordinates,
including frames with no detections. Instantiate one tracker per video;
do not share simultaneous sessions (Ultralytics versions may use a global ID
counter). Buffer is measured in processed frames; no frame skipping in baseline.
Defaults match the documented ByteTrack YAML defaults. The YOLO detector
confidence threshold remains 0.3 by default; Traditional scores are all high,
so low-confidence association is not equivalent between detectors.

The adapter checks the documented axis-aligned N x 8 output format and fails
explicitly if the installed backend differs. See
https://docs.ultralytics.com/reference/trackers/byte_tracker/
and https://docs.ultralytics.com/reference/trackers/track/.

Run tests in the repository's pinned environment:
```bash
python -m pytest tests/common/unit/test_byte_tracker.py tests/yolo/unit/test_object_tracker.py tests/yolo/integration/test_counting_service.py tests/traditional/unit/test_traditional_tracker.py tests/traditional/integration/test_traditional_counting_service.py -v
```
A real backend smoke test uses synthetic boxes and no weights. It requires
Ultralytics and lap; mock tests alone do not certify backend compatibility.

Example (zone coordinates are illustrative; calibrate to the actual video):
```bash
python -m scripts.traditional.count_video data/raw/videos/lemon_07.mp4 outputs/traditional_07.mp4 --line-y 1000 --trigger-buffer 40 --belt-divider 300
```

The counter counts unique confirmed track IDs observed inside the trigger zone,
not every line crossing. Fast objects may skip the zone; false detections,
ID switches and the existing over-segmentation can inflate totals. The counting
service uses bbox center consistently with YOLO, not the region centroid.
