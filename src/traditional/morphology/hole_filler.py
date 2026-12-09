import cv2
import numpy as np


class HoleFiller:
    """Fill background components disconnected from the image border.

    Connectivity describes the background, not the foreground. An optional
    area limit (inclusive, in pixels) preserves larger enclosed regions.
    """

    def __init__(self, connectivity: int = 4, max_hole_area: int | None = None):
        if type(connectivity) is not int or connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
        if max_hole_area is not None and (
            type(max_hole_area) is not int or max_hole_area < 1
        ):
            raise ValueError("max_hole_area must be a positive integer or None")
        self.connectivity = connectivity
        self.max_hole_area = max_hole_area

    def fill(self, mask: np.ndarray) -> np.ndarray:
        """Return a new uint8 binary mask without modifying the input."""
        if (not isinstance(mask, np.ndarray) or mask.ndim != 2
                or mask.size == 0 or mask.dtype != np.uint8):
            raise ValueError("Expected a nonempty 2D uint8 mask")
        if np.any((mask != 0) & (mask != 255)):
            raise ValueError("Binary mask must contain only 0 and 255")

        # Padding makes every original border pixel accessible from the exterior.
        flooded = cv2.copyMakeBorder(
            mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0
        )
        cv2.floodFill(flooded, None, (0, 0), 255, flags=self.connectivity)
        # Original foreground and exterior background are now white.
        # Only enclosed background remains black.
        holes = cv2.bitwise_not(flooded[1:-1, 1:-1])

        if self.max_hole_area is not None and np.any(holes):
            _, labels, stats, _ = cv2.connectedComponentsWithStats(
                holes, connectivity=self.connectivity
            )
            keep = stats[:, cv2.CC_STAT_AREA] <= self.max_hole_area
            keep[0] = False
            holes = keep[labels].astype(np.uint8) * 255

        return cv2.bitwise_or(mask, holes)
