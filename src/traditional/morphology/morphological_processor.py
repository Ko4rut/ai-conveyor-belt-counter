import cv2
import numpy as np

from configs.traditional.morphology import MorphologyConfig
from src.common.profiling import Timer
from .hole_filler import HoleFiller
from .connected_component_filter import ConnectedComponentFilter


class MorphologicalProcessor:
    """Apply morphology to a nonempty uint8 binary mask (0 or 255)."""

    def __init__(self, config: MorphologyConfig | None = None, *, timer: Timer | None = None):
        self.timer = timer if timer is not None else Timer(enabled=False)
        self.config = config or MorphologyConfig()
        self._component_filter = (
            ConnectedComponentFilter(self.config.min_component_area, self.config.component_connectivity)
            if self.config.min_component_area is not None else None
        )
        self._hole_filler = (
            HoleFiller(self.config.hole_connectivity, self.config.max_hole_area)
            if self.config.fill_holes else None
        )
        shapes = {
            "rectangle": cv2.MORPH_RECT,
            "cross": cv2.MORPH_CROSS,
            "ellipse": cv2.MORPH_ELLIPSE,
        }
        size = self.config.kernel_size
        self._kernel = cv2.getStructuringElement(
            shapes[self.config.kernel_shape], (size, size)
        )

    @property
    def kernel(self) -> np.ndarray:
        return self._kernel.copy()

    @staticmethod
    def validate_mask(mask: np.ndarray) -> None:
        if (not isinstance(mask, np.ndarray) or mask.ndim != 2
                or mask.size == 0 or mask.dtype != np.uint8):
            raise ValueError("Expected a nonempty 2D uint8 mask")
        if np.any((mask != 0) & (mask != 255)):
            raise ValueError("Binary mask must contain only 0 and 255")

    @staticmethod
    def _validate_iterations(iterations: int) -> None:
        if type(iterations) is not int or iterations < 0:
            raise ValueError("Iterations must be a nonnegative integer")

    def erode(self, mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        self.validate_mask(mask)
        self._validate_iterations(iterations)
        return cv2.erode(mask, self._kernel, iterations=iterations) if iterations else mask.copy()

    def dilate(self, mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        self.validate_mask(mask)
        self._validate_iterations(iterations)
        return cv2.dilate(mask, self._kernel, iterations=iterations) if iterations else mask.copy()

    def opening(self, mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        self.validate_mask(mask)
        self._validate_iterations(iterations)
        return self._morph(mask, cv2.MORPH_OPEN, iterations)

    def closing(self, mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        self.validate_mask(mask)
        self._validate_iterations(iterations)
        return self._morph(mask, cv2.MORPH_CLOSE, iterations)

    def _morph(self, mask: np.ndarray, operation: int, iterations: int) -> np.ndarray:
        if iterations == 0:
            return mask.copy()
        return cv2.morphologyEx(mask, operation, self._kernel, iterations=iterations)

    def process(self, mask: np.ndarray) -> np.ndarray:
        """Opening -> closing -> area filtering -> hole filling (enabled steps)."""
        with self.timer.measure("morphology.validate"):
            self.validate_mask(mask)
        refined = mask
        if self.config.opening_iterations:
            with self.timer.measure("morphology.opening"):
                refined = self._morph(refined, cv2.MORPH_OPEN, self.config.opening_iterations)
        if self.config.closing_iterations:
            with self.timer.measure("morphology.closing"):
                refined = self._morph(refined, cv2.MORPH_CLOSE, self.config.closing_iterations)
        if self._component_filter is not None:
            with self.timer.measure("morphology.component_filter"):
                refined = self._component_filter.filter(refined)
        if self._hole_filler is not None:
            with self.timer.measure("morphology.hole_filling"):
                refined = self._hole_filler.fill(refined)
        return refined.copy() if refined is mask else refined
