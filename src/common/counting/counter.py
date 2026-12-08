from configs.common.counting import CountingConfig
from .model import TrackedObject


class TriggerZoneCounter:
    """Đếm đối tượng đi vào vùng Trigger Zone."""

    def __init__(self, config: CountingConfig):
        self.config = config

        self.count_a = 0
        self.count_b = 0

        self.counted_ids: set[int] = set()

    def is_in_trigger_zone(
        self,
        obj: TrackedObject
    ) -> bool:

        return (
            self.config.line_y
            < obj.center_y
            < self.config.line_y
            + self.config.trigger_buffer
        )

    def update(
        self,
        objects: list[TrackedObject]
    ) -> None:

        for obj in objects:

            # Bỏ qua đối tượng đã được đếm.
            if obj.track_id in self.counted_ids:
                continue

            # Bỏ qua đối tượng nằm ngoài vùng đếm.
            if not self.is_in_trigger_zone(obj):
                continue

            # Xác định lane và tăng biến đếm.
            if obj.center_x < self.config.belt_divider:
                self.count_a += 1
            else:
                self.count_b += 1

            self.counted_ids.add(obj.track_id)

    @property
    def total(self) -> int:
        return self.count_a + self.count_b