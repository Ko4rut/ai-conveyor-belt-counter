import cv2
import numpy as np
from skimage.morphology import h_maxima

from configs.traditional.marker_suppression import MarkerSuppressionConfig
from .marker_extractor import MarkerExtractor


class ComponentHMaximaMarkerExtractor:
    """Experimental H-maxima on isolated 8-connected foreground components.

    Use the original distance values, not a distance transform of each crop.
    Components inside another component's bounding box must be masked out.
    Global seed labeling and the original component fallback are preserved.
    """

    def __init__(self, config: MarkerSuppressionConfig):
        if (config.h_maxima_height <= 0 or config.gaussian_sigma
                or config.min_peak_distance or config.adaptive_peak_factor
                or config.neighborhood_size != 3):
            raise ValueError("Component H-maxima requires pure H-maxima with a positive height")
        self.config = config
        self.footprint = np.ones((3, 3), np.uint8)

    def process(self, distance_map: np.ndarray) -> np.ndarray:
        MarkerExtractor.validate_distance_map(distance_map)
        foreground = distance_map > 0
        if not np.any(foreground):
            return np.zeros(distance_map.shape, np.int32)

        count, components, stats, _ = cv2.connectedComponentsWithStats(
            foreground.astype(np.uint8), connectivity=8)
        peaks = self._component_peaks(distance_map, components, stats, count)
        _, markers = cv2.connectedComponents(peaks, connectivity=8)
        if self.config.ensure_component_seed:
            self._ensure_component_seeds(markers, distance_map, components, stats, count)
        return markers

    def _component_peaks(self, distance_map, components, stats, count):
        peaks = np.zeros(distance_map.shape, np.uint8)
        for component_id in range(1, count):
            x, y, w, h, _ = map(int, stats[component_id])
            region = components[y:y+h, x:x+w] == component_id
            score = np.where(region, distance_map[y:y+h, x:x+w], np.float32(0))
            local_peaks = h_maxima(np.pad(score, 1), self.config.h_maxima_height,
                                  footprint=self.footprint)[1:-1, 1:-1] != 0
            # Bounding boxes may overlap even when components are disjoint.
            peaks[y:y+h, x:x+w] |= (local_peaks & region).astype(np.uint8)
        return peaks

    @staticmethod
    def _ensure_component_seeds(markers, distance_map, components, stats, count):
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
