import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from configs.dataset import DatasetConfig
from configs.visualization import VisualizationConfig
from src.data.analysis.dataset_analyzer import DatasetAnalyzer
from src.data.dataset.dataset_builder import DatasetBuilder
from src.data.dataset.dataset_manifest import DatasetManifest
from src.data.dataset.dataset_splitter import DatasetSplitter
from src.data.visualization.ground_truth_visualizer import GroundTruthVisualizer


LABEL = "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75 0.25 0.25\n"


@pytest.fixture
def prepared_dataset(tmp_path, frame_factory, pattern_image):
    config = DatasetConfig(
        input_dir=tmp_path / "extracted" / "images",
        report_path=tmp_path / "filtering_report.csv",
        output_dir=tmp_path / "lemon",
        train_videos=("a.mp4",), val_videos=("b.mp4",), test_videos=("c.mp4",)
    )
    config.input_dir.mkdir(parents=True)
    frames = [frame_factory(i, video) for video in ("a.mp4", "b.mp4", "c.mp4")
              for i in (0, 20)]
    for frame in frames:
        assert cv2.imwrite(str(frame.image_path), pattern_image)
    samples = DatasetSplitter(config).split(frames)
    DatasetBuilder(config).build(samples)
    for sample in samples:
        count = 1 if sample.frame.frame_index == 0 else 2
        (config.output_dir / sample.label_path).write_text(LABEL * count, encoding="utf-8")
    return config


def test_analysis_counts_and_geometry(prepared_dataset):
    result = DatasetAnalyzer(prepared_dataset).run()
    assert len(result.images) == 6
    assert len(result.instances) == 9
    assert result.by_split[-1]["instances"] == 9
    assert result.by_split[-1]["mean_instances"] == 1.5
    assert result.by_split[-1]["median_instances"] == 1.5
    assert len(result.by_video) == 3
    assert [row["instances"] for row in result.by_class] == [3, 3, 3]
    instance = result.instances[0]
    assert instance["bbox_width_px"] == pytest.approx(32)
    assert instance["bbox_height_px"] == pytest.approx(24)
    assert instance["area_px"] == pytest.approx(768)
    assert instance["area_pct"] == pytest.approx(25)
    assert instance["center_x"] == instance["center_y"] == 0.5
    assert instance["vertices"] == 4


def test_analysis_rejects_missing_label(prepared_dataset):
    next((prepared_dataset.output_dir / "labels/train").glob("*.txt")).unlink()
    with pytest.raises(FileNotFoundError):
        DatasetAnalyzer(prepared_dataset).run()


def test_manifest_rejects_changed_split(prepared_dataset):
    path = prepared_dataset.output_dir / "dataset_manifest.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fields = reader.fieldnames
    rows[0]["split"] = "test"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Manifest split"):
        DatasetManifest(prepared_dataset).load()


def test_render_preserves_source(prepared_dataset):
    sample = DatasetManifest(prepared_dataset).load()[0]
    path = prepared_dataset.output_dir / sample.image_path
    original_bytes = path.read_bytes()
    label = prepared_dataset.output_dir / sample.label_path
    label_bytes = label.read_bytes()
    preview = GroundTruthVisualizer(prepared_dataset).render(sample)
    assert preview.instance_count == 1
    assert preview.original_rgb.shape == (48, 64, 3)
    assert not np.array_equal(preview.original_rgb, preview.overlay_rgb)
    assert path.read_bytes() == original_bytes
    assert label.read_bytes() == label_bytes


def test_disable_overlay_and_select_samples(prepared_dataset):
    samples = DatasetManifest(prepared_dataset).load()
    visualizer = GroundTruthVisualizer(
        prepared_dataset, VisualizationConfig(show_mask=False, show_outline=False)
    )
    assert len(visualizer.sample_by_video(samples, 1)) == 3
    assert len(visualizer.sample_by_video(samples, 5, split="test")) == 2
    selected = visualizer.select_samples(samples, source_video="a.mp4")
    assert [s.frame.frame_index for s in selected] == [0, 20]
    preview = visualizer.render(selected[0])
    np.testing.assert_array_equal(preview.original_rgb, preview.overlay_rgb)
    with pytest.raises(ValueError):
        visualizer.sample_by_video(samples, 0)


def test_pixel_coordinates_at_image_boundary():
    points = np.array([[0., 0.], [1., 1.]])
    np.testing.assert_array_equal(
        GroundTruthVisualizer.pixel_points(points, 64, 48), [[0, 0], [63, 47]]
    )


def test_notebook_code_cells_compile():
    path = (
        Path(__file__).resolve().parents[3]
        / "notebooks/01_dataset_analysis.ipynb"
    )

    notebook = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert notebook["nbformat"] == 4

    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            compile(
                "".join(cell["source"]),
                str(path),
                "exec"
            )