from dataclasses import dataclass


@dataclass
class VisualizationConfig:
    """Tùy chỉnh lớp phủ ground truth, không đổi dữ liệu nguồn."""

    show_mask: bool = True
    show_outline: bool = True
    show_instance_id: bool = False
    show_class_name: bool = False
    alpha: float = 0.35
    outline_thickness: int = 2
