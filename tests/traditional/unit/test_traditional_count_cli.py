from types import SimpleNamespace

import pytest

from scripts.traditional import count_video
from scripts.traditional.count_video import parse_args


ZONE = ["--line-y", "20", "--trigger-buffer", "10", "--belt-divider", "32"]


def test_legacy_export_and_preview_only():
    args = parse_args(["input.mp4", "output.mp4", *ZONE])
    assert args.video == "input.mp4" and args.output == "output.mp4"
    args = parse_args(["input.mp4", "--show", "--no-save", "--show-masks",
                       "--no-boxes", "--no-ids", *ZONE])
    assert args.show and args.output is None and args.no_boxes and args.show_masks


def test_camera_with_optional_output():
    args = parse_args(["--camera", "0", "--output", "out.mp4", "--show", *ZONE])
    assert args.camera == 0 and args.output == "out.mp4"


@pytest.mark.parametrize("args", [
    ["input.mp4"], ["--camera", "0", "input.mp4", "--show"],
    ["input.mp4", "--no-save"], ["input.mp4", "out.mp4", "--no-save", "--show"],
])
def test_invalid_cli(args):
    with pytest.raises(SystemExit):
        parse_args([*args, *ZONE])


def test_marker_method_defaults_and_explicit_selection():
    args = parse_args(["input.mp4", "output.mp4", *ZONE])
    assert args.marker_method == "local-maxima" and args.h_maxima_height is None
    assert args.h_maxima_backend is None
    args = parse_args(["input.mp4", "output.mp4", *ZONE, "--marker-method", "h-maxima"])
    assert args.marker_method == "h-maxima" and args.h_maxima_height == 5.0
    assert args.h_maxima_backend == "full-frame"
    args = parse_args(["input.mp4", "output.mp4", *ZONE, "--marker-method", "h-maxima",
                       "--h-maxima-height", "2.5"])
    assert args.h_maxima_height == 2.5
    args = parse_args(["input.mp4", "output.mp4", *ZONE, "--marker-method", "h-maxima",
                       "--h-maxima-backend", "component-crop"])
    assert args.h_maxima_backend == "component-crop"


@pytest.mark.parametrize("flags", [
    ["--marker-method", "unknown"],
    ["--h-maxima-backend", "component-crop"],
    ["--h-maxima-backend", "full-frame"],
    ["--marker-method", "h-maxima", "--h-maxima-backend", "unknown"],
    ["--h-maxima-height", "3"],
    ["--marker-method", "h-maxima", "--h-maxima-height", "0"],
    ["--marker-method", "h-maxima", "--h-maxima-height", "-1"],
    ["--marker-method", "h-maxima", "--h-maxima-height", "nan"],
    ["--marker-method", "h-maxima", "--h-maxima-height", "inf"],
])
def test_invalid_marker_flags(flags):
    with pytest.raises(SystemExit):
        parse_args(["input.mp4", "output.mp4", *ZONE, *flags])


@pytest.mark.parametrize("flags,height,backend", [
    ([], None, "full-frame"),
    (["--watershed-method", "component-crop"], None, "full-frame"),
    (["--marker-method", "h-maxima", "--h-maxima-backend", "component-crop",
      "--watershed-method", "component-crop"], 5.0, "component-crop"),
    (["--marker-method", "h-maxima", "--h-maxima-height", "2.5"], 2.5, "full-frame"),
    (["--marker-method", "h-maxima", "--h-maxima-backend", "component-crop"], 5.0, "component-crop"),
])
def test_main_forwards_marker_config(monkeypatch, flags, height, backend):
    args = parse_args(["input.mp4", "output.mp4", *ZONE, *flags])
    monkeypatch.setattr(count_video, "parse_args", lambda: args)
    received = []

    def service(config, *, marker_suppression_config=None, h_maxima_backend="full-frame",
                watershed_method="full-frame"):
        assert watershed_method == args.watershed_method
        assert h_maxima_backend == backend
        received.append(marker_suppression_config)
        return SimpleNamespace(run=lambda *args, **kwargs: None)

    monkeypatch.setattr(count_video, "TraditionalCountingService", service)
    count_video.main()
    if height is None:
        assert received == [None]
    else:
        assert received[0].h_maxima_height == height
        assert received[0].ensure_component_seed
        assert received[0].gaussian_sigma == 0
        assert received[0].min_peak_distance == 0
        assert received[0].adaptive_peak_factor == 0


def test_watershed_method_selection():
    base = ["input.mp4", "output.mp4", *ZONE]
    assert parse_args(base).watershed_method == "full-frame"
    assert parse_args([*base, "--watershed-method", "component-crop"]).watershed_method == "component-crop"
    with pytest.raises(SystemExit):
        parse_args([*base, "--watershed-method", "unknown"])



def test_service_wires_candidate_with_hmax(monkeypatch):
    from src.traditional.counting import service
    from configs.common.counting import CountingConfig
    from configs.traditional.marker_suppression import MarkerSuppressionConfig
    from src.traditional.instance_separation.component_h_maxima import ComponentHMaximaMarkerExtractor

    monkeypatch.setattr(service, "TraditionalTracker",
                        lambda config, *, separator: SimpleNamespace(separator=separator))
    counter = service.TraditionalCountingService(
        CountingConfig(line_y=20, trigger_buffer=10, belt_divider=32),
        marker_suppression_config=MarkerSuppressionConfig(h_maxima_height=5),
        h_maxima_backend="component-crop", watershed_method="component-crop")
    separator = counter._create_tracker().separator
    assert isinstance(separator.marker_extractor, ComponentHMaximaMarkerExtractor)
    assert separator.watershed_segmentor.config.method == "component-crop"
