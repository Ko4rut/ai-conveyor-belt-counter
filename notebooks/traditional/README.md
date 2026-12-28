# Traditional CV notebooks

Existing numbered notebooks are grouped by stage; their content and saved outputs are preserved.

| Folder | Notebooks |
| --- | --- |
| [foreground/](foreground/) | 01 preprocessing, 02 segmentation, 03 morphology and HSV trials, 04 frozen foreground baseline |
| [instance_separation/](instance_separation/) | 05 distance transform, 06 markers, 07 watershed, 11 experimental marker suppression, 12 H-Maxima threshold sweep, 13 component-crop optimization, 15 watershed optimization |
| [shape_refinement/](shape_refinement/) | 10 experimental shape refinement |
| [object_detection/](object_detection/) | 08 object extraction |
| [pipeline/](pipeline/) | 09 end-to-end profiling, 14 paired pipeline re-profiling |

[11_marker_suppression.ipynb](instance_separation/11_marker_suppression.ipynb) evaluates suppression candidates on the frozen validation masks and a GT-mask oracle; the default pipeline stays unchanged. The oracle is only diagnostic.

[09_pipeline_profiling.ipynb](pipeline/09_pipeline_profiling.ipynb) profiles consecutive validation-video frames using the shared Timer. It does not measure ground-truth accuracy. All notebooks resolve the repository root from their working directory.

[12_h_maxima_experiments.ipynb](instance_separation/12_h_maxima_experiments.ipynb) performs a coarse fixed-height sweep using the same predicted validation masks and GT-mask oracle, with instance and marker metrics, timing and optional CSV export. Baseline and pipeline remain unchanged.

[13_h_maxima_optimization.ipynb](instance_separation/13_h_maxima_optimization.ipynb) compares full-frame and component-cropped H-maxima at fixed h=5, with exact label equivalence and stage timing.

[14_pipeline_reprofiling.ipynb](pipeline/14_pipeline_reprofiling.ipynb) benchmarks Local Maxima, full-frame H-Maxima and component-cropped H-Maxima on identical consecutive validation-video frames with fresh trackers, warm-up, rotated run order and exclusive stage timing. It exports report CSVs under `outputs/profiling/`; choose a unique run name. Prediction agreement is not counting accuracy, and the benchmark does not access the test video.

[15_watershed_optimization.ipynb](instance_separation/15_watershed_optimization.ipynb) compares full-frame and component-crop Watershed on identical validation-video inputs with fixed component-cropped H-maxima (h=5). It reports stage latency, exact label equivalence and mismatch pixel counts; the CLI option `--watershed-method component-crop` is experimental. Full-frame remains the default. Plateau tie-breaking can differ; no accuracy or end-to-end speedup is inferred from this stage benchmark.

[10_shape_refinement.ipynb](shape_refinement/10_shape_refinement.ipynb) evaluates optional shape refinement on validation data; it is not enabled in the runtime baseline.
