"""Count directional line crossings without a dependency on YOLO."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Crossing:
    track_id: int
    lane: str


class DualLaneCounter:
    def __init__(self, line_y: int, divider_x: int, buffer: int = 40,
                 direction: str = 'down'):
        if buffer < 0 or direction not in {'up', 'down'}:
            raise ValueError('Invalid buffer or direction')
        self.line_y = line_y
        self.divider_x = divider_x
        self.buffer = buffer
        self.direction = direction
        self.armed: set[int] = set()
        self.counted_ids: set[int] = set()
        self.previous: dict[int, tuple[float, float]] = {}
        self.counts = {'A': 0, 'B': 0}

    def update(self, track_id: int, cx: float, cy: float) -> Crossing | None:
        if track_id in self.counted_ids:
            return None
        distance = (cy - self.line_y) * (1 if self.direction == 'down' else -1)
        if distance < 0:
            if distance <= -self.buffer:
                self.armed.add(track_id)
            self.previous[track_id] = (cx, cy)
            return None
        if track_id not in self.armed:
            return None

        # Interpolate the x-coordinate at the actual crossing.
        px, py = self.previous.pop(track_id)
        fraction = (self.line_y - py) / (cy - py)
        crossing_x = px + fraction * (cx - px)
        lane = 'A' if crossing_x < self.divider_x else 'B'
        self.counts[lane] += 1
        self.counted_ids.add(track_id)
        self.armed.remove(track_id)
        return Crossing(track_id, lane)

    @property
    def total(self) -> int:
        return sum(self.counts.values())
