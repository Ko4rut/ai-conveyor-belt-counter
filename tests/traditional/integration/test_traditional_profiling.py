import cv2
import numpy as np

from src.common.profiling import Timer
from src.traditional.counting.tracker import TraditionalTracker


class EmptyBackend:
    def update(self, detections, frame):
        return []


def test_profiling_preserves_baseline_output_and_records_nested_phases():
    hsv = np.zeros((120, 160, 3), dtype=np.uint8)
    hsv[20:100, 30:110] = (40, 200, 180)
    frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    timer = Timer()
    baseline = TraditionalTracker(tracker=EmptyBackend())
    profiled = TraditionalTracker(tracker=EmptyBackend(), timer=timer)
    expected = baseline.track_frame(frame)
    with timer.measure("frame"):
        actual = profiled.track_frame(frame)
    np.testing.assert_array_equal(expected.instance_labels, actual.instance_labels)
    assert expected.detections == actual.detections
    assert actual.objects == expected.objects == []
    assert actual.detections
    names = {"frame", "foreground", "segmentation", "preprocessing",
             "preprocessing.gaussian_blur", "preprocessing.bgr_to_hsv",
             "segmentation.hsv_threshold", "morphology", "morphology.opening",
             "morphology.component_filter", "morphology.hole_filling",
             "separation", "separation.distance_transform",
             "separation.marker_extraction", "separation.watershed",
             "detection", "detection.region_properties",
             "tracking", "tracking.adapter", "tracking.bytetrack"}
    report = timer.summary()
    assert names <= report.keys()
    assert "detection.label_compaction" not in report
    assert all(s.calls == 1 for s in report.values())
    assert abs(sum(s.self_ms for s in report.values()) - report["frame"].total_ms) < 1e-6
    assert len(timer.samples_ms("frame")) == 1
    assert timer.samples_ms("missing") == ()
    assert baseline.timer.summary() == {}
