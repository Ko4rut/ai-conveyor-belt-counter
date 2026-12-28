from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class ShapeRefinementConfig:
    """Experimental thresholds; not calibrated on the lemon dataset."""

    recover_hull: bool = True
    max_added_fraction: float = 0.20
    min_hull_circularity: float = 0.65
    max_aspect_ratio: float = 2.0
    min_component_circularity: float | None = None

    def __post_init__(self) -> None:
        if type(self.recover_hull) is not bool:
            raise ValueError("recover_hull must be a boolean")
        for value in (self.max_added_fraction, self.min_hull_circularity,
                      self.min_component_circularity):
            if value is not None and (type(value) not in (int, float)
                                      or not isfinite(value) or not 0 <= value <= 1):
                raise ValueError("Fraction and circularity must be in [0, 1]")
        if self.max_added_fraction is None or self.min_hull_circularity is None:
            raise ValueError("Hull thresholds must not be None")
        if (type(self.max_aspect_ratio) not in (int, float)
                or not isfinite(self.max_aspect_ratio) or self.max_aspect_ratio < 1):
            raise ValueError("max_aspect_ratio must be at least 1")
