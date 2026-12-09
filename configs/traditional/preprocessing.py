from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class PreprocessingConfig:
    """Cấu hình tiền xử lý ảnh cho Traditional CV."""

    blur_kernel_size: int = 5
    blur_sigma: float = 0.0
    apply_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)

    def __post_init__(self) -> None:
        k = self.blur_kernel_size
        if type(k) is not int or k < 1 or k % 2 == 0:
            raise ValueError("blur_kernel_size must be a positive odd integer")
        if not isfinite(self.blur_sigma) or self.blur_sigma < 0:
            raise ValueError("blur_sigma must be finite and nonnegative")
        if not isfinite(self.clahe_clip_limit) or self.clahe_clip_limit <= 0:
            raise ValueError("clahe_clip_limit must be finite and positive")
        grid = self.clahe_tile_grid_size
        if len(grid) != 2 or any(type(n) is not int or n < 1 for n in grid):
            raise ValueError("clahe_tile_grid_size must contain two positive integers")
