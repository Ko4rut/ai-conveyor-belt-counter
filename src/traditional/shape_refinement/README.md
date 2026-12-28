# Experimental shape refinement

Independent stage between the frozen MorphologyService and InstanceSeparationService.
Not enabled in TraditionalTracker or the baseline configuration.

```python
from configs.traditional.shape_refinement import ShapeRefinementConfig
from src.traditional.shape_refinement import ShapeRefiner

mask = foreground.process(frame)
refined = ShapeRefiner(ShapeRefinementConfig()).process(mask)
labels = separator.process(refined)
```

The initial candidate uses conditional convex hull per 8-connected component.
Bound the added area relative to original component area; reject elongated,
low-circularity hulls, clipped components and additions contacting another
component. This reduces risk but cannot guarantee that a connected cluster
contains only one fruit. The optional circularity filter is disabled by
default because occluded, elongated and small fruits may have low circularity.

Thresholds (0.20 added fraction, 0.65 hull circularity, 2.0 aspect ratio)
are experimental starting values, not validated lemon parameters.

Validation-only ablation: E0 original mask (no refinement), E1 filter only
(recover_hull=False with min_component_circularity configured), E2 recovery
only (default), E3 combined. Keep the same annotations, Distance Transform,
Marker Extraction and Watershed. Compare foreground IoU/precision/recall,
marker diagnostics, instance precision/recall/F1 at IoU >= 0.5 and count MAE.
Inspect touching clusters, edge fruits and fragments. Do not tune on test data.
No claim of improved accuracy before actual validation. Ellipse fitting is
deferred pending evidence from hull recovery.

```bash
python -m pytest tests/traditional/unit/test_shape_refiner.py -v
```

Run the paired validation ablation in [10_shape_refinement.ipynb](../../../notebooks/traditional/shape_refinement/10_shape_refinement.ipynb). The notebook also reports a GT-mask oracle for diagnosis only.
