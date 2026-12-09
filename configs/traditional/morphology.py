from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MorphologyConfig:
    """Configuration for binary-mask refinement. Zero iterations skip a step."""

    kernel_shape: Literal["rectangle", "cross", "ellipse"] = "ellipse"
    kernel_size: int = 3
    opening_iterations: int = 1
    closing_iterations: int = 1

    def __post_init__(self) -> None:
        if self.kernel_shape not in ("rectangle", "cross", "ellipse"):
            raise ValueError("Unknown kernel shape")
        k = self.kernel_size
        if type(k) is not int or k < 1 or k % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        for n in (self.opening_iterations, self.closing_iterations):
            if type(n) is not int or n < 0:
                raise ValueError("Iterations must be nonnegative integers")
