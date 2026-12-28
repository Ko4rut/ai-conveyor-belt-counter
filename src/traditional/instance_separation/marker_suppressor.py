import cv2
import numpy as np
from skimage.morphology import h_maxima

from configs.traditional.marker_suppression import MarkerSuppressionConfig
from .marker_extractor import MarkerExtractor


class MarkerSuppressor:
    """Experimental drop-in marker extractor; Watershed still uses raw distances.

    Gaussian smoothing changes only the peak search surface. H-maxima suppresses
    peaks by prominence; distance NMS keeps whole seed regions and compares
    representatives only within the same connected foreground component.
    """

    def __init__(self, config: MarkerSuppressionConfig | None = None):
        self.config = config or MarkerSuppressionConfig()
        k = self.config.neighborhood_size
        self.kernel = np.ones((k, k), np.uint8)

    def process(self, distance_map: np.ndarray) -> np.ndarray:
        MarkerExtractor.validate_distance_map(distance_map)
        foreground = distance_map > 0
        if not np.any(foreground):
            return np.zeros(distance_map.shape, np.int32)

        score = distance_map
        if self.config.gaussian_sigma > 0:
            score = cv2.GaussianBlur(distance_map, (0, 0),
                                     self.config.gaussian_sigma,
                                     borderType=cv2.BORDER_CONSTANT)
            score[~foreground] = 0

        if self.config.h_maxima_height > 0:
            # Pad with background to make the external boundary explicit.
            peaks = h_maxima(np.pad(score, 1), self.config.h_maxima_height,
                             footprint=np.ones((3, 3), np.uint8))[1:-1, 1:-1] != 0
        else:
            peaks = score == cv2.dilate(score, self.kernel)
        peaks &= foreground
        _, markers = cv2.connectedComponents(peaks.astype(np.uint8), connectivity=8)

        needs_nms = self.config.min_peak_distance > 0 or self.config.adaptive_peak_factor > 0
        if not needs_nms and not self.config.ensure_component_seed:
            return markers

        count, components, stats, _ = cv2.connectedComponentsWithStats(
            foreground.astype(np.uint8), connectivity=8)
        if needs_nms and np.any(markers):
            markers = self._suppress(markers, components, score, distance_map)
        if self.config.ensure_component_seed:
            # Suppression must not silently erase a whole foreground component.
            seeded = set(np.unique(components[markers > 0]).tolist())
            next_id = int(markers.max()) + 1
            for component_id in range(1, count):
                if component_id in seeded:
                    continue
                x, y, w, h, _ = map(int, stats[component_id])
                region = components[y:y+h, x:x+w] == component_id
                values = np.where(region, distance_map[y:y+h, x:x+w], -1)
                iy, ix = np.unravel_index(int(values.argmax()), values.shape)
                markers[y+iy, x+ix] = next_id
                next_id += 1
        return markers

    def _suppress(self, markers: np.ndarray, components: np.ndarray,
                  score: np.ndarray, distance_map: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(markers)
        ids = markers[ys, xs]
        # Choose the highest-score pixel per seed; break ties by row and column.
        order = np.lexsort((xs, ys, -score[ys, xs], ids))
        sorted_ids = ids[order]
        first = np.r_[True, sorted_ids[1:] != sorted_ids[:-1]]
        representatives = order[first]
        # Process strongest first, with deterministic position tie-breaks.
        ry, rx = ys[representatives], xs[representatives]
        ranked = representatives[np.lexsort((rx, ry, -score[ry, rx]))]

        keep = np.zeros(int(markers.max()) + 1, dtype=np.int32)
        accepted = {}
        next_id = 1
        for i in ranked:
            y, x, seed = int(ys[i]), int(xs[i]), int(ids[i])
            component = int(components[y, x])
            radius = float(distance_map[y, x])
            neighbors = accepted.setdefault(component, [])
            suppressed = False
            for py, px, pr in neighbors:
                # Smaller radius avoids aggressively erasing a small neighboring fruit.
                limit = max(self.config.min_peak_distance,
                            self.config.adaptive_peak_factor * min(radius, pr))
                if (y-py)**2 + (x-px)**2 < limit**2:
                    suppressed = True
                    break
            if not suppressed:
                keep[seed] = next_id
                neighbors.append((y, x, radius))
                next_id += 1
        return keep[markers]
