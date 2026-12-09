import cv2
import numpy as np


class ConnectedComponentFilter:
    """Remove independent foreground components smaller than min_area pixels."""

    def __init__(self, min_area: int, connectivity: int = 8):
        if type(min_area) is not int or min_area < 1:
            raise ValueError("min_area must be a positive integer")
        if type(connectivity) is not int or connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        self.min_area = min_area
        self.connectivity = connectivity

    def filter(self, mask: np.ndarray) -> np.ndarray:
        """Return a new binary mask; preserve all pixels in retained components."""
        if (not isinstance(mask, np.ndarray) or mask.ndim != 2
                or mask.size == 0 or mask.dtype != np.uint8):
            raise ValueError("Expected a nonempty 2D uint8 mask")
        if np.any((mask != 0) & (mask != 255)):
            raise ValueError("Binary mask must contain only 0 and 255")
        _, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask, connectivity=self.connectivity
        )
        keep = stats[:, cv2.CC_STAT_AREA] >= self.min_area
        keep[0] = False
        return keep[labels].astype(np.uint8) * 255
