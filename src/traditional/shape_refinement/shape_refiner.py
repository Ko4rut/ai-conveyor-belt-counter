import cv2
import numpy as np

from configs.traditional.shape_refinement import ShapeRefinementConfig


class ShapeRefiner:
    """Optionally filter components and conservatively fill concavities.

    Input and output are binary uint8 masks (0/255). Input is never modified.
    Hull recovery operates on one 8-connected component at a time and must
    not join it to another component. It does not infer hidden objects.
    """

    def __init__(self, config: ShapeRefinementConfig | None = None):
        self.config = config or ShapeRefinementConfig()

    @staticmethod
    def _circularity(contour: np.ndarray) -> float:
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            return 0.0
        return min(1.0, 4 * np.pi * cv2.contourArea(contour) / perimeter ** 2)

    def process(self, mask: np.ndarray) -> np.ndarray:
        if (not isinstance(mask, np.ndarray) or mask.ndim != 2
                or mask.size == 0 or mask.dtype != np.uint8):
            raise ValueError("Expected a nonempty 2D uint8 mask")
        if np.any((mask != 0) & (mask != 255)):
            raise ValueError("Binary mask must contain only 0 and 255")

        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        result = mask.copy()
        height, width = mask.shape

        for label_id in range(1, count):
            x, y, w, h, area = map(int, stats[label_id])
            x0, y0 = max(0, x - 1), max(0, y - 1)
            x1, y1 = min(width, x + w + 1), min(height, y + h + 1)
            component = labels[y0:y1, x0:x1] == label_id
            binary = component.astype(np.uint8)
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL,
                                            cv2.CHAIN_APPROX_SIMPLE)
            if len(contours) != 1:
                continue
            contour = contours[0]
            roi = result[y0:y1, x0:x1]
            # A clipped object has incomplete geometry; do not filter or repair it.
            if x == 0 or y == 0 or x + w == width or y + h == height:
                continue
            threshold = self.config.min_component_circularity
            if threshold is not None and self._circularity(contour) < threshold:
                roi[component] = 0
                continue
            if not self.config.recover_hull or len(contour) < 3:
                continue

            hull = cv2.convexHull(contour)
            (_, _), (rw, rh), _ = cv2.minAreaRect(hull)
            if min(rw, rh) == 0 or max(rw, rh) / min(rw, rh) > self.config.max_aspect_ratio:
                continue
            if self._circularity(hull) < self.config.min_hull_circularity:
                continue
            filled = np.zeros_like(binary)
            cv2.fillConvexPoly(filled, hull, 1)
            added = (filled != 0) & ~component
            if not np.any(added) or np.count_nonzero(added) / area > self.config.max_added_fraction:
                continue
            # Reject contact with other original or already recovered foreground.
            neighborhood = cv2.dilate(added.astype(np.uint8), np.ones((3, 3), np.uint8)) != 0
            other = ((labels[y0:y1, x0:x1] != 0) | (roi != 0)) & ~component
            if np.any(neighborhood & other):
                continue
            roi[added] = 255

        return result
