import pytest

from configs.dataset import DatasetConfig
from src.data.dataset.dataset_splitter import DatasetSplitter


def config():
    return DatasetConfig(train_videos=("a.mp4",), val_videos=("b.mp4",),
                         test_videos=("c.mp4",))


def test_split_by_video_and_order(frame_factory):
    frames = [frame_factory(20), frame_factory(0, "c.mp4"),
              frame_factory(0, "b.mp4"), frame_factory(0)]
    result = DatasetSplitter(config()).split(frames)
    assert [(s.frame.source_video, s.frame.frame_index, s.split) for s in result] == [
        ("a.mp4", 0, "train"), ("a.mp4", 20, "train"),
        ("b.mp4", 0, "val"), ("c.mp4", 0, "test")
    ]
    assert frames[0].frame_index == 20
    assert result[0].image_path.as_posix() == "images/train/a_frame_000000.png"
    assert result[0].label_path.as_posix() == "labels/train/a_frame_000000.txt"


def test_overlapping_video_assignment():
    cfg = config()
    cfg.test_videos = ("a.mp4",)
    with pytest.raises(ValueError, match="Duplicate"):
        DatasetSplitter(cfg).video_mapping()


def test_unassigned_video(frame_factory):
    with pytest.raises(ValueError, match="Unassigned"):
        DatasetSplitter(config()).split([frame_factory(source_video="unknown.mp4")])


def test_missing_video(frame_factory):
    with pytest.raises(ValueError, match="No accepted frames"):
        DatasetSplitter(config()).split([frame_factory()])


def test_duplicate_frame(frame_factory):
    frame = frame_factory()
    with pytest.raises(ValueError, match="Duplicate input frame"):
        DatasetSplitter(config()).split([frame, frame])


def test_empty_configured_split():
    cfg = config()
    cfg.val_videos = ()
    with pytest.raises(ValueError, match="No videos configured"):
        DatasetSplitter(cfg).video_mapping()
