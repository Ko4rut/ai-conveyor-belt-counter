# Instance Separation — baseline

The frozen foreground baseline is not changed. This module consumes its 0/255
mask and computes an L2 distance map in pixels; DistanceTransform does not extract markers or count instances. Zero padding defines outside-image pixels as background, so
border-touching and all-foreground masks have finite distances. This is an
explicit modeling choice; clipped objects may have shifted or weak peaks.

Modules:

- `distance_transform.py`: distance map (implemented).
- `marker_extractor.py`: basic 3×3 local maxima and 8-connected seed labels (implemented).
- `watershed_segmentor.py`: split foreground using markers and distance map (implemented).
- `instance_separation_service.py`: compose stages and expose instance labels (implemented).

The default exact Euclidean transform is a reference, not a speed-optimized
choice. Approximate mask sizes 3 and 5 can be benchmarked later. Do not normalize
raw distances in the runtime module. Visualization may use display scaling.

Run `python -m pytest tests/traditional/unit/test_distance_transform.py -v`
and then `notebooks/traditional/05_distance_transform.ipynb`. The notebook uses
validation only, reports distance runtime separately, and does not tune or open test.

## Marker extraction baseline

`MarkerExtractor().process(distance_map)` returns an int32 seed label map
(0 = no seed, positive labels = seed regions). Grayscale dilation with a 3×3
window finds neighborhood maxima; positive equal pixels are grouped using
8-connected components. No random selection, peak pruning or smoothing.
This simple equality filter may retain flat shoulders and spurious maxima;
it is intentionally not a robust regional-maxima detector. Keep distinct
seed regions even when they may belong to the same object. Watershed uses these seed regions without pruning.

Run `python -m pytest tests/traditional/unit/test_marker_extractor.py -v`
and `notebooks/traditional/06_marker_extraction.ipynb` on validation. Its
representative points are only for diagnostics; polygon coverage is not
final instance recall. Do not tune on test.

## Watershed baseline

`WatershedSegmentor().process(refined_mask, distance_map, markers)` runs
Scikit-image marker-controlled watershed on negative Euclidean distance,
restricted to the foreground, with 8-connectivity and watershed_line=False.
Positive seed IDs are preserved; zero means background or an unseeded region.
No smoothing, marker pruning, compactness penalty or random selection.

`InstanceSeparationService().process(refined_mask)` composes the three stages
and returns an int32 label map. The service takes a mask, not a BGR frame;
call MorphologyService first. The service accepts injected stage instances.

Run `python -m pytest tests/traditional/unit/test_watershed_segmentor.py -v`
and `notebooks/traditional/07_watershed_segmentation.ipynb`. The notebook
reports one-to-one instance matches at IoU >= 0.5 and per-frame count MAE,
plus separate timing for all four stages, on validation only. This is not
video crossing count. Overseeding from stage 2 is intentionally retained.
