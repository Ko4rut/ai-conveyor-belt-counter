import cv2
import pytest

from configs.extraction import ExtractionConfig
from src.data.raw.raw_reader import RawVideoReader
from src.data.extraction.frame_extractor import FrameExtractor
from src.data.extraction.model import FrameMetadata


def test_extract_selected_frames(sample_video, tmp_path):
    config = ExtractionConfig(output_dir=tmp_path / "images")
    extractor = FrameExtractor(config)
    indices = [0, 10, 20]
    with RawVideoReader(str(sample_video)) as reader:
        records = extractor.extract(reader, indices)

    assert len(records) == 3
    assert [record.frame_index for record in records] == indices
    for record in records:
        assert isinstance(record, FrameMetadata)
        assert record.source_video == sample_video.name
        assert record.timestamp_seconds == pytest.approx(record.frame_index / 30)
        assert record.image_path.name == f"sample_frame_{record.frame_index:06d}.jpg"
        assert record.image_path.is_file()
        image = cv2.imread(str(record.image_path))
        assert image is not None
        assert image.shape[:2] == (record.height, record.width) == (48, 64)
        assert image.mean() == pytest.approx(record.frame_index * 5 + 20, abs=8)


def test_empty_indices(sample_video, tmp_path):
    output_dir = tmp_path / "images"
    extractor = FrameExtractor(ExtractionConfig(output_dir=output_dir))
    with RawVideoReader(str(sample_video)) as reader:
        assert extractor.extract(reader, []) == []
    assert not list(output_dir.glob("*.jpg"))


def test_invalid_index(sample_video, tmp_path):
    extractor = FrameExtractor(ExtractionConfig(output_dir=tmp_path / "images"))
    with RawVideoReader(str(sample_video)) as reader:
        with pytest.raises(IndexError):
            extractor.extract(reader, [30])


def test_image_write_failure(sample_video, tmp_path, monkeypatch):
    extractor = FrameExtractor(ExtractionConfig(output_dir=tmp_path / "images"))
    # Mô phỏng lỗi ghi ảnh mà không cần thay đổi quyền file hệ thống.
    monkeypatch.setattr(cv2, "imwrite", lambda *args, **kwargs: False)
    with RawVideoReader(str(sample_video)) as reader:
        with pytest.raises(RuntimeError, match="Cannot save image"):
            extractor.extract(reader, [0])
