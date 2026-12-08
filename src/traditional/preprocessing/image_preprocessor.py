from dataclasses import dataclass

import cv2
import numpy as np

from configs.traditional.preprocessing import PreprocessingConfig


@dataclass
class PreprocessingResult:
    """Các ảnh trung gian cùng kích thước với ảnh đầu vào."""

    blurred_bgr: np.ndarray
    hsv: np.ndarray


class ImagePreprocessor:
    """Giảm nhiễu và chuyển BGR sang HSV; không thay đổi ảnh nguồn."""

    def __init__(self, config: PreprocessingConfig | None = None):
        self.config = config or PreprocessingConfig()
        self._clahe = None
        if self.config.apply_clahe:
            self._clahe = cv2.createCLAHE(
                clipLimit=self.config.clahe_clip_limit,
                tileGridSize=self.config.clahe_tile_grid_size,
            )

    def process(self, frame: np.ndarray) -> PreprocessingResult:
        if (not isinstance(frame, np.ndarray) or frame.ndim != 3
                or frame.shape[2] != 3 or frame.size == 0
                or frame.dtype != np.uint8):
            raise ValueError("Expected a nonempty uint8 BGR image (H, W, 3)")

        k = self.config.blur_kernel_size
        blurred = (frame.copy() if k == 1 else cv2.GaussianBlur(
            frame, (k, k), self.config.blur_sigma
        ))
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        if self._clahe is not None:
            h, s, v = cv2.split(hsv)
            hsv = cv2.merge((h, s, self._clahe.apply(v)))
        return PreprocessingResult(blurred_bgr=blurred, hsv=hsv)
