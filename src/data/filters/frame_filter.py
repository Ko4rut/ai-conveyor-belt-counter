import numpy as np

from configs.filtering import FilteringConfig

from ..extraction.model import FrameMetadata
from .model import FilterResult
from .blur_detector import BlurDetector
from .duplicate_detector import DuplicateDetector


class FrameFilter:
    """
    Kết hợp các phương pháp đánh giá chất lượng
    để quyết định giữ hoặc loại bỏ một frame.
    """

    def __init__(self, config: FilteringConfig):
        self.config = config

        # Khởi tạo các detector.
        self.blur_detector = BlurDetector(config)
        self.duplicate_detector = DuplicateDetector(config)

        # Lưu ảnh được giữ lại gần nhất.
        self.reference_image: np.ndarray | None = None
        self.reference_frame: FrameMetadata | None = None

    def reset(self) -> None:
        """
        Xóa thông tin ảnh tham chiếu khi
        bắt đầu xử lý một video mới.
        """

        self.reference_image = None
        self.reference_frame = None

    def update_reference(
        self,
        frame: FrameMetadata,
        image: np.ndarray
    ) -> None:
        """
        Cập nhật frame được giữ lại thành
        ảnh tham chiếu mới.
        """

        self.reference_frame = frame
        self.reference_image = image.copy()

    def filter_frame(
        self,
        frame: FrameMetadata,
        image: np.ndarray
    ) -> FilterResult:
        """
        Đánh giá và sàng lọc một frame.
        """

        # Reset nếu chuyển sang một video khác.
        if (
            self.reference_frame is not None
            and self.reference_frame.source_video
            != frame.source_video
        ):
            self.reset()

        # BƯỚC 1: Đánh giá độ mờ.
        blur_score = self.blur_detector.calculate_score(
            image
        )

        is_blurry = self.blur_detector.is_blurry(
            blur_score
        )

        # Chỉ loại ảnh mờ nếu chức năng được bật.
        if self.config.enable_blur_filter and is_blurry:
            return FilterResult(
                frame=frame,
                blur_score=blur_score,
                accepted=False,
                reason="blurry"
            )

        # BƯỚC 2: Đánh giá độ tương đồng.
        similarity_score = None
        reference_path = None

        if self.reference_image is not None:
            similarity_score = (
                self.duplicate_detector.calculate_score(
                    image,
                    self.reference_image
                )
            )

            reference_path = self.reference_frame.image_path

            is_duplicate = (
                self.duplicate_detector.is_duplicate(
                    similarity_score
                )
            )

            # Chỉ loại ảnh tương tự nếu chức năng được bật.
            if (
                self.config.enable_duplicate_filter
                and is_duplicate
            ):
                return FilterResult(
                    frame=frame,
                    blur_score=blur_score,
                    similarity_score=similarity_score,
                    reference_image=reference_path,
                    accepted=False,
                    reason="duplicate"
                )

        # BƯỚC 3: Giữ lại frame.
        result = FilterResult(
            frame=frame,
            blur_score=blur_score,
            similarity_score=similarity_score,
            reference_image=reference_path,
            accepted=True,
            reason="accepted"
        )

        # BƯỚC 4: Cập nhật ảnh tham chiếu.
        self.update_reference(frame, image)

        return result