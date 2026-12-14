import pytest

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
