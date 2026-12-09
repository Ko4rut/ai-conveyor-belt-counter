from abc import ABC, abstractmethod

import numpy as np


class Segmentor(ABC):
    """Generate a uint8 binary mask (H, W), with values 0 or 255."""

    @abstractmethod
    def segment(self, image: np.ndarray) -> np.ndarray:
        raise NotImplementedError
