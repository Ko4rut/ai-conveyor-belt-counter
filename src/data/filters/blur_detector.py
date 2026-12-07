import cv2
import numpy as np

from configs.filtering import FilteringConfig


class BlurDetector:
    """
    Đánh giá độ mờ của ảnh bằng phương pháp
    Variance of Laplacian.
    """

    def __init__(self, config: FilteringConfig):
        self.config = config

    def calculate_score(self, image: np.ndarray) -> float:
        """
        Tính điểm sắc nét của ảnh.

        Args:
            image: Ảnh BGR dưới dạng NumPy Array.

        Returns:
            Điểm phương sai Laplacian của ảnh.
        """

        # Kiểm tra ảnh đầu vào có hợp lệ không.
        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        # Chuyển ảnh màu sang ảnh xám.
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Áp dụng toán tử Laplacian.
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)

        # Tính phương sai của kết quả Laplacian.
        score = laplacian.var()

        return float(score)

    def is_blurry(self, score: float) -> bool:
        """
        Kiểm tra ảnh có bị mờ dựa trên ngưỡng
        được thiết lập trong config.
        """

        return score < self.config.blur_threshold