from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ColorSegmentationConfig:
    """Validated OpenCV HSV bounds (inclusive)."""

    lower_bound: tuple[int, int, int]
    upper_bound: tuple[int, int, int]

    def __post_init__(self) -> None:
        for bound in (self.lower_bound, self.upper_bound):
            if len(bound) != 3 or any(
                type(value) is not int or not 0 <= value <= maximum
                for value, maximum in zip(bound, (179, 255, 255))
            ):
                raise ValueError("Expected three integer HSV bounds: H 0..179, S/V 0..255")
        if any(low > high for low, high in zip(self.lower_bound, self.upper_bound)):
            raise ValueError("Lower bounds must not exceed upper bounds")
        object.__setattr__(self, "lower_bound", tuple(self.lower_bound))
        object.__setattr__(self, "upper_bound", tuple(self.upper_bound))


@dataclass(frozen=True)
class HSVCalibrationConfig:
    """Percentile heuristic; use training data only."""

    lower_percentile: float = 5.0
    upper_percentile: float = 95.0
    max_pixels_per_image: int = 20_000
    seed: int = 42

    def __post_init__(self) -> None:
        low, high = self.lower_percentile, self.upper_percentile
        if not (isfinite(low) and isfinite(high) and 0 <= low < high <= 100):
            raise ValueError("Expected 0 <= lower_percentile < upper_percentile <= 100")
        if type(self.max_pixels_per_image) is not int or self.max_pixels_per_image < 1:
            raise ValueError("max_pixels_per_image must be a positive integer")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
