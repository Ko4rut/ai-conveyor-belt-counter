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

## Model training on Google Colab

Package the validated dataset locally (do not upload dataset files to GitHub):

```powershell
python -m scripts.yolo.package_dataset
```

Upload `datasets/lemon-baseline-v1.zip` to `MyDrive/ai-conveyor-belt-counter/datasets/` in your Google Drive. The ZIP contains the original images, final labels and manifest, not the Windows-specific data.yaml. Keep it private if your source-data rights do not permit redistribution.

Open [02_model_training.ipynb](https://colab.research.google.com/github/Ko4rut/ai-conveyor-belt-counter/blob/refactor/split-deeplearning/notebooks/yolo/02_model_training.ipynb) in Colab, select a GPU runtime, and run setup/validation first. Use a unique run name and run the 2-epoch smoke test before the 100-epoch baseline. The notebook clones the repository, installs only the Colab-specific requirements, extracts data locally, regenerates YAML and writes checkpoints and experiment metadata to Drive. GPU availability and runtime duration are not guaranteed. The training notebook does not evaluate the test split.

Open [03_model_evaluation.ipynb](https://colab.research.google.com/github/Ko4rut/ai-conveyor-belt-counter/blob/refactor/split-deeplearning/notebooks/yolo/03_model_evaluation.ipynb) to evaluate a completed run on validation; set explicit test confirmation only after model and configuration are frozen. Box and mask metrics are not counting accuracy. A separate tracking/counting ground truth is required.

Baseline defaults are in `configs/yolo/training.py`: YOLOv8n-seg, imgsz 640, batch 8, epochs 100, patience 20, seed 42 and mild augmentation. These are starting settings, not optimized hyperparameters. Every run uses a new directory and records the archive SHA256, source commit and software versions. Interrupted runs preserve available checkpoints; automatic resume is not implemented. Do not reuse a run name for a fresh experiment.

## Video counting

Use the trained `best.pt` checkpoint from Drive. Keep weights and videos out of Git.

```powershell
python -m pip install lap==0.5.14
python -m scripts.yolo.count_video --show
```

The defaults use `lemon_01.mp4`, `weights/best.pt`, CPU and the coordinates in `configs/common/counting.py`. Results are saved to `results/lemon_01_counted.mp4`. Omit `--show` for headless operation, or set `--device 0` for an available CUDA GPU. Press q to stop the local preview; an early stop exports only processed frames. Existing output videos are not overwritten. The export preserves frame size and source FPS, but does not copy audio. Processing FPS includes the frame loop, tracking, counting, rendering and writing, not model loading. It is not necessarily the playback FPS.

For another video, pass explicit input, output, and coordinates via `--video`, `--output`, `--line-y`, `--trigger-buffer` and `--belt-divider`. Coordinates must fit the original video frame. Do not assume one geometry works for all videos. Trigger Zone uses strict bounds, counts each track ID at most once, and does not guarantee correct counts if tracks switch IDs or skip the zone.

For Colab GPU, open [04_video_counting.ipynb](https://colab.research.google.com/github/Ko4rut/ai-conveyor-belt-counter/blob/refactor/split-deeplearning/notebooks/yolo/04_video_counting.ipynb). Mount Drive, select the trained run and video, configure counting coordinates, and run headless. The notebook writes an MP4 to Drive. It does not measure counting accuracy; independent manual counts for each lane are required.

```powershell
python -m pytest tests/yolo/unit/test_object_tracker.py tests/yolo/integration/test_counting_service.py -v
```

The tests use fake tracking results and small synthetic videos, not model weights or real fruit counts.

## Source organization

- `src/data/` and the existing dataset/annotation configs: shared data preparation and ground truth.
- `src/yolo/`, `configs/yolo/`, `scripts/yolo/`, `notebooks/yolo/`, `tests/yolo/`: YOLO training, evaluation and counting pipeline.
- `src/common/counting/`, `configs/common/counting.py`, `tests/common/`: shared track model, counting logic and ROI configuration.
- `tests/data/`: shared data unit and integration tests; `tests/conftest.py` remains the shared fixture entry point.
- `src/traditional/`, `configs/traditional/`, `scripts/traditional/`, `notebooks/traditional/`, `tests/traditional/`: reserved for future traditional CV implementation.

Run all tests from the repository root with `python -m pytest`. Run groups with `python -m pytest tests/yolo`, `python -m pytest tests/common`, or `python -m pytest tests/data`. Colab notebooks currently clone `refactor/split-deeplearning`; after merging, update the notebook branch and Colab links to `main` before deleting the refactor branch. Existing saved notebook outputs are historical, not results of rerunning the refactored code. Dataset, checkpoints and existing output locations are unchanged.
