import json
import platform
from dataclasses import asdict
from pathlib import Path

from configs.yolo.training import TrainingConfig
from .model_loader import ModelLoader


class ModelTrainer:
    """Chạy một lần huấn luyện mới và ghi lại cấu hình thực nghiệm."""

    def __init__(self, config: TrainingConfig):
        self.config = config

    def run(self, data_yaml: Path, project: Path, name: str,
            dataset_sha256: str, git_commit: str):
        import torch
        import ultralytics

        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("Run name must be a single directory name")
        data_yaml = Path(data_yaml).resolve()
        project = Path(project).resolve()
        if not data_yaml.is_file():
            raise FileNotFoundError(data_yaml)
        run_dir = project / name
        if run_dir.exists():
            raise FileExistsError(f"Run already exists: {run_dir}")
        if self.config.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; select a GPU runtime")
        model = ModelLoader.load(self.config.model)
        run_dir.mkdir(parents=True, exist_ok=False)
        metadata = {
            "training_config": asdict(self.config),
            "dataset_sha256": dataset_sha256,
            "git_commit": git_commit,
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "ultralytics": ultralytics.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "status": "running",
        }
        metadata_path = run_dir / "experiment.json"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        try:
            model.train(
                data=str(data_yaml), project=str(project), name=name,
                exist_ok=True, pretrained=True, optimizer="AdamW",
                lr0=0.001, weight_decay=0.0005,
                deterministic=True, val=True, plots=True, save=True,
                cache=False, **{k: v for k, v in asdict(self.config).items() if k != "model"}
            )
            best = run_dir / "weights/best.pt"
            if not best.is_file():
                raise RuntimeError(f"Missing best checkpoint: {best}")
        except (Exception, KeyboardInterrupt):
            metadata["status"] = "interrupted_or_failed"
            metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            raise
        metadata["status"] = "completed"
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        return run_dir
