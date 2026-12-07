import cv2
import numpy as np

from skimage.metrics import structural_similarity
from configs.filtering import FilteringConfig


class DuplicateDetector:
    """
    Đánh giá độ tương đồng giữa hai ảnh
    bằng phương pháp SSIM.
    """

    def __init__(self, config: FilteringConfig):
        self.config = config

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Tiền xử lý ảnh trước khi tính SSIM.
        """

        # Kiểm tra ảnh đầu vào.
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        # Chuyển ảnh BGR thành ảnh xám.
        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

        # Giảm kích thước ảnh để tối ưu tính toán.
        resized = cv2.resize(
            gray,
            self.config.similarity_image_size,
            interpolation=cv2.INTER_AREA
        )

        return resized

    def calculate_score(
        self,
        image: np.ndarray,
        reference_image: np.ndarray
    ) -> float:
        """
        Tính độ tương đồng giữa ảnh hiện tại
        và ảnh tham chiếu.
        """

        # Tiền xử lý hai ảnh.
        current = self.preprocess(image)
        reference = self.preprocess(reference_image)

        # Tính Structural Similarity Index.
        score = structural_similarity(
            current,
            reference,
            data_range=255
        )

        return float(score)

    def is_duplicate(self, score: float) -> bool:
        """
        Kiểm tra hai ảnh có quá giống nhau không.
        """

        return score >= self.config.similarity_threshold