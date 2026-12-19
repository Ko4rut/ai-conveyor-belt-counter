# Traditional CV notebooks

Notebooks are grouped by stage. Existing numbered notebooks keep their original names and content.

| Folder | Notebooks |
| --- | --- |
| [foreground/](foreground/) | 01 preprocessing, 02 segmentation, 03 morphology and HSV experiments, 04 frozen foreground baseline |
| [instance_separation/](instance_separation/) | 05 distance transform, 06 markers, 07 watershed |
| [object_detection/](object_detection/) | 08 object extraction |
| [pipeline/](pipeline/) | 09 end-to-end profiling |
| [shape_refinement/](shape_refinement/) | 10 experimental shape refinement |

[10_shape_refinement.ipynb](shape_refinement/10_shape_refinement.ipynb) compares foreground masks, markers and instance metrics on validation with the downstream stages fixed. Its GT-mask oracle is diagnostic only. Candidate thresholds are not tuned.

[09_pipeline_profiling.ipynb](pipeline/09_pipeline_profiling.ipynb) measures timing on consecutive validation-video frames using the shared Timer. It does not measure ground-truth accuracy. All notebooks resolve the repository root from their working directory.
