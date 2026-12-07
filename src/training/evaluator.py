import json
from pathlib import Path

from .model_loader import ModelLoader


class ModelEvaluator:
    """Đánh giá checkpoint đã chọn; test phải được yêu cầu rõ ràng."""

    def run(self, run_dir: Path, data_yaml: Path, dataset_sha256: str,
            split: str = "val", confirm_test: bool = False, device=0):
        run_dir = Path(run_dir).resolve()
        data_yaml = Path(data_yaml).resolve()
        if split not in {"val", "test"}:
            raise ValueError("Evaluation split must be val or test")
        if split == "test" and not confirm_test:
            raise ValueError("Confirm final test evaluation after freezing the model")
        metadata = json.loads((run_dir / "experiment.json").read_text(encoding="utf-8"))
        if metadata["status"] != "completed" or metadata["dataset_sha256"] != dataset_sha256:
            raise ValueError("Run incomplete or dataset fingerprint differs")
        config = metadata["training_config"]
        weights = run_dir / "weights/best.pt"
        if not weights.is_file():
            raise FileNotFoundError(weights)
        output = run_dir / "evaluation" / split
        if output.exists():
            raise FileExistsError(f"Evaluation already exists: {output}")
        model = ModelLoader.load(weights)
        metrics = model.val(
            data=str(data_yaml), split=split, imgsz=config["imgsz"],
            batch=config["batch"], max_det=config["max_det"], device=device,
            project=str(output.parent), name=output.name, exist_ok=False, plots=True
        )
        result = {key: float(value) for key, value in metrics.results_dict.items()}
        output.mkdir(parents=True, exist_ok=True)
        (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
