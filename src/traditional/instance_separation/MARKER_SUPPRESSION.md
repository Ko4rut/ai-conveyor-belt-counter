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

[12_h_maxima_experiments.ipynb](../../../notebooks/traditional/instance_separation/12_h_maxima_experiments.ipynb) performs a coarse fixed-height sweep using the same predicted validation masks and GT-mask oracle, with instance and marker metrics, timing and optional CSV export. The default baseline remains unchanged.


## Run in the counting pipeline

Select the marker extractor at runtime. Existing commands still use Local
Maxima 3x3 (no fallback). H-maxima uses the same component fallback and
otherwise unchanged settings as notebook 12.

```bash
python -m scripts.traditional.count_video input.mp4 baseline.mp4 --line-y 700 --trigger-buffer 100 --belt-divider 540 --marker-method local-maxima
python -m scripts.traditional.count_video input.mp4 hmax.mp4 --line-y 700 --trigger-buffer 100 --belt-divider 540 --marker-method h-maxima --h-maxima-height 5
```

Adjust the example counting coordinates to the original frame size and belt
geometry. Omit the output path and use `--show --no-save --show-masks` for a
preview. The default H-maxima height of 5.0 is a provisional validation
candidate, not a tuned deployment setting. The height flag is only accepted
with H-maxima and must be finite and positive. Tracking, Watershed and counting
are unchanged. H-maxima is currently experimental and may be too slow for live
camera use.


## Component-cropped H-maxima (experimental, not a CLI default)

[13_h_maxima_optimization.ipynb](../../../notebooks/traditional/instance_separation/13_h_maxima_optimization.ipynb)
compares the existing full-frame extractor against
`ComponentHMaximaMarkerExtractor` at fixed h=5 on validation. The candidate
uses the original distance map, isolates each 8-connected foreground component
inside its bounding box, pads by one pixel, then assembles peaks for global
labeling and the same fallback. It rejects smoothing and distance NMS configs
rather than silently changing their behavior.

Run the synthetic equivalence tests before the notebook:

```bash
python -m pytest tests/traditional/unit/test_marker_suppressor.py tests/traditional/unit/test_component_h_maxima.py -v
```

The notebook checks exact raw peak labels, final marker labels and watershed
labels, profiles the reference and candidate, and reports paired median
marker time and crop area ratios. Use `MAX_IMAGES=2`, `REPEATS=1` for a smoke
run, then restore `MAX_IMAGES=None`, `REPEATS=3` for full validation.
No test data or threshold tuning is used.

A full validation run at h=5 on 25 frames (three timing repetitions per
frame and mask source) reported 1097.37 -> 155.56 ms mean marker time on
predicted masks (7.05x), and 1084.92 -> 150.50 ms on oracle masks (7.21x).
All 50 frame/mask pairs had identical raw peak labels, final marker labels
and watershed labels. This is validation evidence, not end-to-end FPS or
proof of equivalence for every possible image/height.

The component backend is now opt-in for pipeline testing. Existing commands
keep their previous behavior: local-maxima by default and full-frame H-maxima
when H-maxima is selected without a backend flag.

```bash
python -m scripts.traditional.count_video input.mp4 --show --no-save --show-masks --no-boxes --no-ids --line-y 700 --trigger-buffer 100 --belt-divider 540 --marker-method h-maxima --h-maxima-height 5 --h-maxima-backend component-crop
```

Use `--h-maxima-backend full-frame` for the unoptimized reference. The backend
flag is accepted only with `--marker-method h-maxima`. Keep the same video,
zone, display settings and processed frame count for end-to-end timing.

