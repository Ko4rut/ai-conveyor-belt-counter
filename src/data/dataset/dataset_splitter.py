from configs.dataset import DatasetConfig

from ..extraction.model import FrameMetadata
from .model import DatasetSample, Split, SPLITS


class DatasetSplitter:
    """Phân chia frame theo video nguồn để tránh leakage giữa các tập."""

    def __init__(self, config: DatasetConfig):
        self.config = config

    def video_mapping(self) -> dict[str, Split]:
        """Kiểm tra mỗi video chỉ thuộc một tập."""
        mapping: dict[str, Split] = {}
        groups = (
            ("train", self.config.train_videos),
            ("val", self.config.val_videos),
            ("test", self.config.test_videos),
        )
        for split, videos in groups:
            if not videos:
                raise ValueError(f"No videos configured for {split}")
            for video in videos:
                if not video or video in mapping:
                    raise ValueError(f"Duplicate or invalid source video: {video}")
                mapping[video] = split

        return mapping

    def split(self, frames: list[FrameMetadata]) -> list[DatasetSample]:
        """Tạo danh sách sample theo cấu hình, không làm thay đổi input."""
        mapping = self.video_mapping()
        samples: list[DatasetSample] = []
        seen_frames = set()
        seen_paths = set()

        for frame in sorted(frames, key=lambda f: (f.source_video, f.frame_index)):
            if frame.source_video not in mapping:
                raise ValueError(f"Unassigned source video: {frame.source_video}")

            key = (frame.source_video, frame.frame_index)
            path = frame.image_path.resolve()
            if key in seen_frames or path in seen_paths:
                raise ValueError(f"Duplicate input frame: {key}")
            seen_frames.add(key)
            seen_paths.add(path)

            samples.append(DatasetSample(frame, mapping[frame.source_video]))

        missing = set(mapping) - {sample.frame.source_video for sample in samples}
        if missing:
            raise ValueError(f"No accepted frames for configured videos: {sorted(missing)}")

        for split in SPLITS:
            if not any(sample.split == split for sample in samples):
                raise ValueError(f"Empty dataset split: {split}")

        return samples
