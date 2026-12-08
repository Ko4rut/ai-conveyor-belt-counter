from dataclasses import dataclass


@dataclass
class CountingConfig:
    """Cấu hình vùng đếm trên băng chuyền."""

    line_y: int = 1000
    trigger_buffer: int = 40
    belt_divider: int = 300