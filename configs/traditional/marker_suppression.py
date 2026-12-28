from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class MarkerSuppressionConfig:
    """Independent experimental controls; distances are in source-image pixels."""

    neighborhood_size: int = 3
    gaussian_sigma: float = 0.0
    h_maxima_height: float = 0.0
    min_peak_distance: float = 0.0
    adaptive_peak_factor: float = 0.0
    ensure_component_seed: bool = True

    def __post_init__(self) -> None:
        size = self.neighborhood_size
        if type(size) is not int or size < 3 or size % 2 == 0:
            raise ValueError("neighborhood_size must be an odd integer >= 3")
        for value in (self.gaussian_sigma, self.h_maxima_height,
                      self.min_peak_distance, self.adaptive_peak_factor):
            if type(value) not in (int, float) or not isfinite(value) or value < 0:
                raise ValueError("Suppression parameters must be finite and nonnegative")
        if type(self.ensure_component_seed) is not bool:
            raise ValueError("ensure_component_seed must be a boolean")
