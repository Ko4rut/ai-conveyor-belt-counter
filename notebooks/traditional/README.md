# Traditional CV notebooks

Existing numbered notebooks are grouped by stage; their content and saved outputs are preserved.

| Folder | Notebooks |
| --- | --- |
| [foreground/](foreground/) | 01 preprocessing, 02 segmentation, 03 morphology and HSV trials, 04 frozen foreground baseline |
| [instance_separation/](instance_separation/) | 05 distance transform, 06 markers, 07 watershed, 11 experimental marker suppression |
| [object_detection/](object_detection/) | 08 object extraction |
| [pipeline/](pipeline/) | 09 end-to-end profiling |

[11_marker_suppression.ipynb](instance_separation/11_marker_suppression.ipynb) evaluates suppression candidates on the frozen validation masks and a GT-mask oracle; the default pipeline stays unchanged. The oracle is only diagnostic.

[09_pipeline_profiling.ipynb](pipeline/09_pipeline_profiling.ipynb) profiles consecutive validation-video frames using the shared Timer. It does not measure ground-truth accuracy. All notebooks resolve the repository root from their working directory.
