from dataclasses import dataclass


@dataclass
class TrackedObject:
    """Đối tượng được theo dõi tại một frame."""

    track_id: int

    x_min: float
    y_min: float
    x_max: float
    y_max: float

    confidence: float

    @property
    def center_x(self) -> float:
        return (self.x_min + self.x_max) / 2

    @property
    def center_y(self) -> float:
        return (self.y_min + self.y_max) / 2