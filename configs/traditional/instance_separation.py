from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DistanceTransformConfig:
    """L2 distance: 0 = exact, 3 or 5 = OpenCV chamfer approximation."""

    mask_size: Literal[0, 3, 5] = 0

    def __post_init__(self) -> None:
        if type(self.mask_size) is not int or self.mask_size not in (0, 3, 5):
            raise ValueError("mask_size must be 0, 3 or 5")


@dataclass(frozen=True)
class MarkerExtractionConfig:
    """Basic local maxima baseline; no threshold tuning or peak filtering."""

    neighborhood_size: int = 3
    connectivity: Literal[4, 8] = 8

    def __post_init__(self) -> None:
        size = self.neighborhood_size
        if type(size) is not int or size < 3 or size % 2 == 0:
            raise ValueError("neighborhood_size must be an odd integer >= 3")
        if type(self.connectivity) is not int or self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")


@dataclass(frozen=True)
class WatershedConfig:
    """Pixel connectivity and experimental watershed backend."""

    connectivity: Literal[4, 8] = 8

    method: Literal["full-frame", "component-crop"] = "full-frame"

    def __post_init__(self) -> None:
        if self.method not in ("full-frame", "component-crop"):
            raise ValueError("Unknown watershed method")
        if type(self.connectivity) is not int or self.connectivity not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")
