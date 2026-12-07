from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingConfig:
    """Cấu hình baseline; chỉ điều chỉnh dựa trên train/validation."""

    model: str = "yolov8n-seg.pt"
    imgsz: int = 640
    epochs: int = 100
    batch: int = 8
    patience: int = 20
    seed: int = 42
    device: str | int = 0
    workers: int = 2
    amp: bool = True
    save_period: int = 10
    # Augmentation nhẹ; không áp dụng lên val/test.
    mosaic: float = 0.0
    mixup: float = 0.0
    copy_paste: float = 0.0
    fliplr: float = 0.5
    flipud: float = 0.0
    degrees: float = 0.0
    translate: float = 0.1
    scale: float = 0.25
    hsv_h: float = 0.015
    hsv_s: float = 0.4
    hsv_v: float = 0.3
    mask_ratio: int = 4
    overlap_mask: bool = True
    max_det: int = 300

    def __post_init__(self):
        if self.imgsz < 32 or self.imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")
        if min(self.epochs, self.batch, self.save_period, self.mask_ratio, self.max_det) < 1:
            raise ValueError("epochs, batch, save_period, mask_ratio and max_det must be positive")
        if self.workers < 0 or self.patience < 0:
            raise ValueError("workers and patience must be nonnegative")
