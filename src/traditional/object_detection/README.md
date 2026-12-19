# Object extraction baseline

`ObjectDetector().process(instance_label_map)` accepts a nonempty 2D nonnegative int32 map. Zero is background. Each positive ID yields one immutable `Detection`, sorted by original label ID, without filtering. Labels are passed directly to regionprops; no compaction, inverse map or label remapping. Sparse IDs within the supported range are preserved. To avoid excessive allocations in scipy.ndimage.find_objects, IDs above 1,000,000 are rejected before region extraction. This intentionally narrows the previous arbitrary-int32-label contract; there is no compaction fallback. Disconnected pixels sharing a label are treated as one instance.

`bbox` is `(x_min, y_min, x_max, y_max)` with exclusive upper bounds; `centroid` is `(x, y)` in pixel coordinates; `area` is pixel count. Width and height are derived from the bbox. Label IDs are frame-local, not track IDs. No confidence scores or merging are fabricated.

Run `python -m pytest tests/traditional/unit/test_object_detector.py -v` and `notebooks/traditional/object_detection/08_object_detection.ipynb`. Validation checks geometry and timing, not video crossing counts. Existing watershed over-segmentation is intentionally retained.
