from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MorphologyConfig:
    """Configuration for binary-mask refinement. Zero iterations skip a step."""

    kernel_shape: Literal["rectangle", "cross", "ellipse"] = "ellipse"
    kernel_size: int = 3
    opening_iterations: int = 1
    closing_iterations: int = 1

    fill_holes: bool = False
    hole_connectivity: Literal[4, 8] = 4
    max_hole_area: int | None = None

    min_component_area: int | None = None
    component_connectivity: Literal[4, 8] = 8

    def __post_init__(self) -> None:
        if self.min_component_area is not None and (
            type(self.min_component_area) is not int or self.min_component_area < 1
        ):
            raise ValueError("min_component_area must be a positive integer or None")
        if type(self.component_connectivity) is not int or self.component_connectivity not in (4, 8):
            raise ValueError("component_connectivity must be 4 or 8")
        if type(self.fill_holes) is not bool:
            raise ValueError("fill_holes must be a boolean")
        if type(self.hole_connectivity) is not int or self.hole_connectivity not in (4, 8):
            raise ValueError("hole_connectivity must be 4 or 8")
        if self.max_hole_area is not None and (
            type(self.max_hole_area) is not int or self.max_hole_area < 1
        ):
            raise ValueError("max_hole_area must be a positive integer or None")
        if self.kernel_shape not in ("rectangle", "cross", "ellipse"):
            raise ValueError("Unknown kernel shape")
        k = self.kernel_size
        if type(k) is not int or k < 1 or k % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        for n in (self.opening_iterations, self.closing_iterations):
            if type(n) is not int or n < 0:
                raise ValueError("Iterations must be nonnegative integers")
