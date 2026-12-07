# ai-conveyor-belt-counter
Real-time dual-lane conveyor belt monitoring and product counting using YOLO, ByteTrack, and OpenCV.

## Dataset preparation

Run from the repository root after video extraction and filtering:

```powershell
python -m scripts.prepare_dataset
```

The script reads accepted rows from `data/filtered/filtering_report.csv`, copies the filtered images into `datasets/lemon/images/{train,val,test}`, creates matching label directories and writes `dataset_manifest.csv`. Paths in the filtering report are interpreted relative to the repository root unless absolute. Re-run filtering if the source paths no longer point to the local filtered images.

The default split in `configs/dataset.py` is by source video: train 01/02/03/05/06, validation 07, test 04. It is a provisional experiment split, not a guarantee of independence across different clips from the same recording session.

Annotate the images using instance segmentation with class `0: lemon`. Export YOLO polygon labels to the matching `labels/{train,val,test}` directories. Do not create empty label files for unlabeled images; an empty file is reserved for a reviewed image with no objects.

After annotation:

```powershell
python -m scripts.prepare_dataset --validate-labels
```

This checks image dimensions, split consistency, label presence, class IDs, normalized polygon coordinates and nonzero polygon area, then generates `data.yaml`. It does not verify annotation accuracy or guarantee training readiness beyond structural checks. Review labels visually before training. The generated dataset is ignored by Git. If the split or source images change, use a new dataset directory rather than deleting existing annotated data.

Run tests with `python -m pytest tests/ -v`.
