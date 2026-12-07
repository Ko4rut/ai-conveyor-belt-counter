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

## Import Roboflow annotations

Export a reviewed YOLO segmentation dataset without geometric preprocessing or augmentation. Extract the ZIP to `datasets/roboflow-export/` while preserving the original `datasets/lemon/` and its manifest.

```powershell
python -m scripts.import_annotations --dry-run
python -m scripts.import_annotations
```

The importer validates the class mapping, manifest, one-to-one image and label coverage, original split membership, image dimensions, image similarity (SSIM and mean absolute pixel difference), and polygon syntax before copying labels. It never changes source images or overwrites conflicting labels. Identical labels can be imported again safely. Image similarity thresholds in `configs/annotation.py` are conservative heuristics, not proof of geometric equivalence; visually review overlays and the original Roboflow version settings. If an image comparison fails, investigate rather than bypass the check. Empty labels require manual confirmation; only use `--allow-empty-labels` for reviewed background-only images.

The successful import writes `datasets/lemon/annotation_report.csv` and `datasets/lemon/data.yaml`. These structural checks do not guarantee semantic annotation accuracy. Review instance boundaries and missing objects before training.

## Audit exported annotations

If annotation import fails on a polygon, audit the entire export before editing labels:

```powershell
python -m scripts.audit_annotations
```

Reports are written to `datasets/annotation-audit/annotation_audit.csv` (issue details, one-based line numbers, raw label rows and pixel bounding coordinates where available) and `annotation_audit_summary.csv` (per-split counts plus totals). Errors produce exit code 1 **after** the reports are written. Error counts are issue counts, not necessarily counts of invalid polygon rows: one row can have multiple errors. Warnings do not count as invalid rows. The small-polygon area warning threshold defaults to 16 square pixels and is configurable; it is not a removal rule. Exact duplicate detection covers identical ordered vertex lists excluding a repeated closing vertex, not all geometrically equivalent polygons.

The audit is read-only with respect to source images and labels. Inspect the reports before correcting polygons or deleting false positives. Empty labels require manual review. The importer remains responsible for class mapping, manifest coverage, split consistency and image matching. No automatic cleaning is performed.

## Review and clean annotation errors

```powershell
python -m scripts.clean_annotations --prepare-review
```

Open `datasets/annotation-audit/cleaning_review.csv` and the corresponding images in `cleaning_previews/`. Each row represents one polygon, even if it has multiple errors. For each error, enter `remove` only if visual review confirms a false positive, or enter `replace` and supply a correct, single-line YOLO polygon in the replacement column. Warnings default to `keep`; review them visually. Do not keep structurally invalid polygons. Save the CSV as UTF-8 without changing the source row or file identity. If correcting annotations in Roboflow instead, re-export and regenerate the review.

```powershell
python -m scripts.clean_annotations --apply
python -m scripts.import_annotations --export-dir datasets/roboflow-cleaned --dry-run
python -m scripts.import_annotations --export-dir datasets/roboflow-cleaned
```

The cleaner creates a separate export, preserves the original images and labels, applies only explicit decisions and audits the staged result before publishing it. It refuses to overwrite a review or cleaned export, and does not publish a dataset with invalid or empty labels. If you need to rerun after changing decisions, move the prior cleaned export to a separate directory first. This does not establish semantic correctness; inspect the affected objects, especially in validation and test.

## Dataset analysis and ground truth review

After importing and validating the final dataset, open [notebooks/01_dataset_analysis.ipynb](notebooks/01_dataset_analysis.ipynb) in VS Code with the Python and Jupyter extensions. Select the repository virtual environment as the notebook kernel. If needed, install `ipykernel` using `python -m pip install ipykernel`. Existing requirements include OpenCV, NumPy, Polars and Matplotlib.

Run the notebook from top to bottom. It reads the existing manifest and final YOLO labels under `datasets/lemon/`, validates them again, and displays tables, plots, and original/overlay image pairs inline. No new CSV or image files are required. The notebook resolves the repository root when launched from the root or notebooks directory. Use the configurable review section to inspect all images in pages or select a video/frame. Ground truth refers to the current reviewed annotations, not model predictions. Visual inspection cannot guarantee annotation completeness; use the test split only for label quality checks and final evaluation, not model tuning. Keep the video-based split fixed. The instance row count is not the number of unique fruits across video frames.
