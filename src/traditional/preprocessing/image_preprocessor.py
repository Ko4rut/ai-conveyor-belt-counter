from dataclasses import dataclass

import cv2
import numpy as np

from configs.traditional.preprocessing import PreprocessingConfig
from src.common.profiling import Timer


@dataclass
class PreprocessingResult:
    """Lưu trữ kết quả của quá trình tiền xử lý."""

    blurred_bgr: np.ndarray
    hsv: np.ndarray


class ImagePreprocessor:
    """Thực hiện tiền xử lý ảnh cho Traditional CV."""

    def __init__(
        self,
        config: PreprocessingConfig | None = None, *, timer: Timer | None = None
    ):
        if config is None:
            config = PreprocessingConfig()

        self.timer = timer if timer is not None else Timer(enabled=False)
        self.config = config
        self._clahe = None

        if self.config.apply_clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=self.config.clahe_tile_grid_size
            )

    @staticmethod
    def validate_frame(frame: np.ndarray) -> None:
        """Kiểm tra tính hợp lệ của ảnh đầu vào."""

        if not isinstance(frame, np.ndarray):
            raise ValueError("Frame must be a NumPy array")

        if frame.size == 0:
            raise ValueError("Frame must not be empty")

        if frame.ndim != 3:
            raise ValueError("Frame must have 3 dimensions")

        if frame.shape[2] != 3:
            raise ValueError("Frame must have 3 color channels")

        if frame.dtype != np.uint8:
            raise ValueError("Frame dtype must be uint8")

    def apply_gaussian_blur(
        self,
        frame: np.ndarray
    ) -> np.ndarray:
        """Giảm nhiễu bằng bộ lọc Gaussian."""

        kernel_size = self.config.blur_kernel_size
        sigma = self.config.blur_sigma

        if kernel_size == 1:
            return frame.copy()

        kernel = (kernel_size, kernel_size)

        blurred_frame = cv2.GaussianBlur(
            frame,
            kernel,
            sigma
        )

        return blurred_frame

    @staticmethod
    def convert_to_hsv(
        frame: np.ndarray
    ) -> np.ndarray:
        """Chuyển đổi ảnh BGR sang HSV."""

        hsv_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        return hsv_frame

    def apply_clahe(
        self,
        hsv_frame: np.ndarray
    ) -> np.ndarray:
        """Tăng cường tương phản trên kênh Value."""

        if self._clahe is None:
            return hsv_frame.copy()

        hue, saturation, value = cv2.split(hsv_frame)

        enhanced_value = self._clahe.apply(value)

        enhanced_hsv = cv2.merge(
            (hue, saturation, enhanced_value)
        )

        return enhanced_hsv

    def process(
        self,
        frame: np.ndarray
    ) -> PreprocessingResult:
        """Điều phối toàn bộ quá trình tiền xử lý."""

        with self.timer.measure("preprocessing.validate"):
            self.validate_frame(frame)
        with self.timer.measure("preprocessing.gaussian_blur"):
            blurred_frame = self.apply_gaussian_blur(frame)
        with self.timer.measure("preprocessing.bgr_to_hsv"):
            hsv_frame = self.convert_to_hsv(blurred_frame)
        if self.config.apply_clahe:
            with self.timer.measure("preprocessing.clahe"):
                hsv_frame = self.apply_clahe(hsv_frame)

        result = PreprocessingResult(
            blurred_bgr=blurred_frame,
            hsv=hsv_frame
        )

        return result
