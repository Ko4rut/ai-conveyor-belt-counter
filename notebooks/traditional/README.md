# Traditional CV

Notebooks 01–08 cover individual baseline stages. [09_pipeline_profiling.ipynb](09_pipeline_profiling.ipynb) profiles consecutive validation-video frames using the shared Timer. Configure warm-up, sample count, OpenCV threads, rendering and optional encoding; inspect inclusive/exclusive phase times and export comparable reports. It does not measure ground-truth accuracy or use test payloads.


[11_marker_suppression.ipynb](instance_separation/11_marker_suppression.ipynb) evaluates marker suppression candidates on frozen validation masks and a GT-mask oracle. The default Traditional pipeline remains unchanged.
