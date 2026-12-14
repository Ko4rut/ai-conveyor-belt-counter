from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    """Frame-local label, pixel area and XY coordinates; bbox upper bounds exclusive."""

    label_id: int
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    area: int

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]
