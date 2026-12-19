# Experimental marker suppression

The existing MarkerExtractor and default InstanceSeparationService remain
unchanged. Use the new MarkerSuppressor explicitly:

```python
from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.traditional.instance_separation.marker_suppressor import MarkerSuppressor
from src.traditional.instance_separation import InstanceSeparationService

separator = InstanceSeparationService(
    marker_extractor=MarkerSuppressor(MarkerSuppressionConfig(h_maxima_height=2.0))
)
labels = separator.process(refined_mask)
```

Independent hypotheses: larger neighborhood, Gaussian smoothing (peak search
only), H-maxima (prominence, replaces local-maxima extraction), fixed distance
NMS, radius-scaled NMS. NMS preserves full surviving seed regions, compares
representative points within the same 8-connected foreground component, and
uses the smaller of two raw distance radii for adaptive separation. The
optional fallback adds a seed at the strongest raw distance pixel in any
unseeded component. Watershed always receives the original distance map.

Parameters are exploratory, not tuned. The fallback does not remove noise or
guarantee one seed per real fruit in a connected cluster. Evaluation uses
validation masks and a separate GT-mask oracle; no test tuning. Accuracy is
not established until experimental results are available.

Notebook: [11_marker_suppression.ipynb](../../../notebooks/traditional/instance_separation/11_marker_suppression.ipynb).

```bash
python -m pytest tests/traditional/unit/test_marker_suppressor.py -v
```

[12_h_maxima_experiments.ipynb](../../../notebooks/traditional/instance_separation/12_h_maxima_experiments.ipynb) performs a coarse fixed-height sweep using the same predicted validation masks and GT-mask oracle, with instance and marker metrics, timing and optional CSV export. Baseline and pipeline remain unchanged.
