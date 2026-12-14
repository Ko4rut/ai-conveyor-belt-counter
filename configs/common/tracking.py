from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ByteTrackConfig:
    """Shared ByteTrack settings. Buffer is measured in processed frames."""

    track_high_thresh: float = 0.25
    track_low_thresh: float = 0.1
    new_track_thresh: float = 0.25
    track_buffer: int = 30
    match_thresh: float = 0.8
    fuse_score: bool = True

    def __post_init__(self) -> None:
        values = (self.track_high_thresh, self.track_low_thresh,
                  self.new_track_thresh, self.match_thresh)
        if any(isinstance(v, bool) or not isinstance(v, (int, float))
               or not math.isfinite(v) or not 0 <= v <= 1 for v in values):
            raise ValueError("Tracking thresholds must be finite numbers in [0, 1]")
        if self.track_low_thresh >= self.track_high_thresh:
            raise ValueError("Low threshold must be below high threshold")
        if type(self.track_buffer) is not int or self.track_buffer < 1:
            raise ValueError("track_buffer must be a positive integer")
        if type(self.fuse_score) is not bool:
            raise ValueError("fuse_score must be bool")
