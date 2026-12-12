# Instance Separation — stage 1

The frozen foreground baseline is not changed. This module consumes its 0/255
mask and computes an L2 distance map in pixels; it does not extract markers or
count instances. Zero padding defines outside-image pixels as background, so
border-touching and all-foreground masks have finite distances. This is an
explicit modeling choice; clipped objects may have shifted or weak peaks.

Planned modules (after validation of distance maps):

- `distance_transform.py`: distance map (implemented).
- `marker_extractor.py`: independent seeds, taking object-scale variation into account.
- `watershed_segmentor.py`: split foreground using markers and distance map.
- `instance_separation_service.py`: compose stages and expose instance labels.

The default exact Euclidean transform is a reference, not a speed-optimized
choice. Approximate mask sizes 3 and 5 can be benchmarked later. Do not normalize
raw distances in the runtime module. Visualization may use display scaling.

Run `python -m pytest tests/traditional/unit/test_distance_transform.py -v`
and then `notebooks/traditional/05_distance_transform.ipynb`. The notebook uses
validation only, reports distance runtime separately, and does not tune or open test.
