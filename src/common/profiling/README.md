# Timer

Lightweight, standard-library-only wall-clock profiling for sequential CPU
pipelines. Optional Timer injection is supported by TraditionalTracker and its default stages. Algorithms are unchanged.

```python
from src.common.profiling import Timer

timer = Timer()
for frame in frames:
    with timer.measure("frame"):
        with timer.measure("foreground"):
            mask = foreground.process(frame)
        with timer.measure("instance_separation"):
            labels = separator.process(mask)
        with timer.measure("object_detection"):
            detections = detector.process(labels)

for phase, stats in timer.summary().items():
    print(phase, stats.calls, stats.mean_ms, stats.p95_ms)
```

Use the same Timer instance across nested service calls (dependency injection)
if you want parent and child measurements in a single report. The module does
not log or perform disk I/O in measured scopes.

- Uses monotonic `time.perf_counter_ns()`; statistics are in milliseconds.
- Repeated names aggregate samples. Use distinct/dotted names for distinct phases.
- `total_ms` includes nested scopes; `self_ms` excludes direct child scope time
  (which includes their descendants). Do not sum inclusive parent/child totals.
- `mean_ms`, `min_ms`, `max_ms`, `p50_ms`, `p95_ms`, `p99_ms` and `calls`
  are reported. Percentiles use nearest rank.
- `Timer(enabled=False)` returns no-op contexts without reading the clock.
- `reset()` clears samples after warm-up; cannot reset inside an active scope.
- Exceptions propagate; their elapsed time is recorded. Summary includes only
  completed scopes.
- One instance per sequential video/worker. Not thread-safe or async-safe.
- Exact percentiles require retaining one integer duration per call, so memory
  grows with measurement count. Reset between benchmark sessions.
- CPU wall-clock measurements include scheduling and blocking; CUDA operations
  may be asynchronous. Synchronize appropriately in GPU-specific benchmarks.
- Small measurement overhead remains. Do not print per frame in benchmark
  loops. Report source resolution, warm-up, thread count, preview and export
  settings consistently when comparing runs.

Run `python -m pytest tests/common/unit/test_timer.py -v`. See notebooks/traditional/pipeline/09_pipeline_profiling.ipynb for the instrumented Traditional pipeline. YOLO-specific instrumentation is deferred.

