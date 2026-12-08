import math

from configs.extraction import ExtractionConfig
from src.common.video import VideoMetadata


class FrameSampler:
    """
    Lựa chọn các frame từ video dựa trên
    tần suất lấy mẫu được cấu hình.
    """

    def __init__(self, config: ExtractionConfig):
        self.config = config

    def sample(self, metadata: VideoMetadata) -> list[int]:
        """
        Tính danh sách frame index cần trích xuất.
        """

        fps = metadata.fps
        frame_count = metadata.frame_count
        sampling_fps = self.config.sampling_fps

        # Kiểm tra dữ liệu đầu vào
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Invalid video FPS")

        if frame_count <= 0:
            raise ValueError("Invalid frame count")

        if not math.isfinite(sampling_fps) or sampling_fps <= 0:
            raise ValueError("Invalid sampling FPS")

        # Không thể lấy nhiều frame hơn FPS gốc
        if sampling_fps > fps:
            raise ValueError("Sampling FPS exceeds video FPS")

        # Khoảng cách giữa hai frame được lấy mẫu
        interval = fps / sampling_fps

        indices: list[int] = []

        sample_index = 0

        while True:
            # Tính vị trí frame tiếp theo
            frame_index = round(sample_index * interval)

            # Dừng khi vượt quá giới hạn video
            if frame_index >= frame_count:
                break

            indices.append(frame_index)

            sample_index += 1

        return indices