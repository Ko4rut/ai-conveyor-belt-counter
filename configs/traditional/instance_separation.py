from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class DistanceTransformConfig:
    """L2 distance: 0 = exact, 3 or 5 = OpenCV chamfer approximation."""

    mask_size: Literal[0, 3, 5] = 0

    def __post_init__(self) -> None:
        if type(self.mask_size) is not int or self.mask_size not in (0, 3, 5):
            raise ValueError("mask_size must be 0, 3 or 5")
