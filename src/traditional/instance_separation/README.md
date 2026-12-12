# Instance Separation — stages 1–2

The frozen foreground baseline is not changed. This module consumes its 0/255
mask and computes an L2 distance map in pixels; DistanceTransform does not extract markers or count instances. Zero padding defines outside-image pixels as background, so
border-touching and all-foreground masks have finite distances. This is an
explicit modeling choice; clipped objects may have shifted or weak peaks.

Planned modules (after validation of distance maps):

- `distance_transform.py`: distance map (implemented).
- `marker_extractor.py`: basic 3×3 local maxima and 8-connected seed labels (implemented).
- `watershed_segmentor.py`: split foreground using markers and distance map.
- `instance_separation_service.py`: compose stages and expose instance labels.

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
seed regions even when they may belong to the same object. Watershed and
instance evaluation are still pending.

Run `python -m pytest tests/traditional/unit/test_marker_extractor.py -v`
and `notebooks/traditional/06_marker_extraction.ipynb` on validation. Its
representative points are only for diagnostics; polygon coverage is not
final instance recall. Do not tune on test.
