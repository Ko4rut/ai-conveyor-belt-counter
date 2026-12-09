"""Provisional lemon foreground baseline selected on validation, not test."""

from configs.traditional.morphology import MorphologyConfig
from configs.traditional.preprocessing import PreprocessingConfig
from configs.traditional.segmentation import ColorSegmentationConfig


BASELINE_PREPROCESSING = PreprocessingConfig(blur_kernel_size=5, apply_clahe=False)
BASELINE_SEGMENTATION = ColorSegmentationConfig(
    lower_bound=(19, 102, 19),
    upper_bound=(69, 255, 243),
)
BASELINE_MORPHOLOGY = MorphologyConfig(
    kernel_shape="rectangle",
    kernel_size=7,
    opening_iterations=1,
    closing_iterations=0,
    fill_holes=True,
    hole_connectivity=8,
    max_hole_area=None,
    min_component_area=898,
    component_connectivity=8,
)
