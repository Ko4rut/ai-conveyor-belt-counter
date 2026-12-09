from pathlib import Path

import cv2

from configs.extraction import ExtractionConfig
from src.common.video import RawVideoReader
from .model import FrameMetadata


class FrameExtractor:
    """
    Trích xuất các frame được lựa chọn từ video,
    lưu thành ảnh và tạo metadata tương ứng.
    """

    def __init__(self, config: ExtractionConfig):
        self.config = config

    def extract(
        self,
        reader: RawVideoReader,
        indices: list[int]
    ) -> list[FrameMetadata]:
        """
        Trích xuất frame dựa trên danh sách frame index.

        Args:
            reader: RawVideoReader đã được mở.
            indices: Danh sách index cần trích xuất.

        Returns:
            Danh sách metadata của các ảnh đã lưu.
        """

        metadata = reader.read_metadata()

        # FPS phải hợp lệ để tính timestamp của frame.
        if metadata.fps <= 0:
            raise ValueError("Invalid video FPS")

        # Tạo thư mục lưu ảnh nếu chưa tồn tại.
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        extracted_frames: list[FrameMetadata] = []

        for index in indices:

            # Đọc frame từ video.
            frame = reader.read_frame(index)

            # Tên ảnh bao gồm tên video và frame index
            # để tránh trùng tên giữa các video.
            image_name = (
                f"{metadata.path.stem}_"
                f"frame_{index:06d}."
                f"{self.config.image_format}"
            )

            image_path = output_dir / image_name

            # Lưu frame thành file ảnh.
            success = cv2.imwrite(
                str(image_path), frame
            )

            if not success:
                raise RuntimeError(
                    f"Cannot save image: {image_path}"
                )

            # Lấy kích thước thực tế của ảnh.
            height, width = frame.shape[:2]

            # Tạo metadata cho ảnh vừa lưu.
            frame_metadata = FrameMetadata(
                source_video=metadata.filename,
                frame_index=index,
                timestamp_seconds=index / metadata.fps,
                image_path=image_path,
                width=width,
                height=height
            )

            extracted_frames.append(frame_metadata)

        return extracted_frames