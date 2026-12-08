import cv2
import numpy as np
import pytest

from configs.traditional.preprocessing import PreprocessingConfig
from src.common.video import RawVideoReader
from src.traditional.preprocessing import ImagePreprocessor, PreprocessingResult


@pytest.mark.parametrize("apply_clahe", [False, True])
def test_video_frames_flow_into_preprocessor(sample_video, apply_clahe):
    config = PreprocessingConfig(apply_clahe=apply_clahe)
    preprocessor = ImagePreprocessor(config)
    count = 0

    with RawVideoReader(sample_video) as reader:
        for frame in reader.iter_frames():
            original = frame.copy()
            result = preprocessor.process(frame)
            assert isinstance(result, PreprocessingResult)
            np.testing.assert_array_equal(frame, original)
            assert result.blurred_bgr.shape == result.hsv.shape == frame.shape
            assert result.blurred_bgr.dtype == result.hsv.dtype == np.uint8
            expected_blurred = cv2.GaussianBlur(original, (5, 5), 0.0)
            np.testing.assert_array_equal(result.blurred_bgr, expected_blurred)
            expected_hsv = cv2.cvtColor(expected_blurred, cv2.COLOR_BGR2HSV)
            if apply_clahe:
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                expected_hsv[:, :, 2] = clahe.apply(expected_hsv[:, :, 2])
            np.testing.assert_array_equal(result.hsv, expected_hsv)
            count += 1

    assert count == 30
    assert reader.capture is None
