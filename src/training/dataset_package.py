import hashlib
import stat
import tempfile
from dataclasses import replace
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

from configs.dataset import DatasetConfig
from src.data.dataset.dataset_builder import DatasetBuilder
from src.data.dataset.dataset_manifest import DatasetManifest
from src.data.dataset.dataset_validator import DatasetValidator
from src.data.dataset.model import SPLITS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DatasetPackage:
    """Đóng gói dataset đã kiểm tra, tái tạo YAML trên runtime đích."""

    @staticmethod
    def validate(config: DatasetConfig):
        root = Path(config.output_dir).resolve()
        samples = DatasetManifest(config).load()
        counts = DatasetValidator(config).validate_labels(samples)
        expected = {root / s.image_path for s in samples}
        for split in SPLITS:
            folder = root / "images" / split
            actual = set(folder.iterdir())
            if actual != {p for p in expected if p.parent == folder}:
                raise ValueError(f"Unexpected image files in {folder}")
        return samples, counts

    @classmethod
    def pack(cls, config: DatasetConfig, destination: Path) -> Path:
        root = Path(config.output_dir).resolve()
        destination = Path(destination).resolve()
        if root in destination.parents:
            raise ValueError("Archive must be outside dataset directory")
        if destination.exists():
            raise FileExistsError(f"Archive already exists: {destination}")
        samples, _ = cls.validate(config)
        paths = [Path("dataset_manifest.csv")]
        for sample in samples:
            paths.extend((sample.image_path, sample.label_path))
        # Giữ provenance, không mang data.yaml có đường dẫn tuyệt đối Windows.
        if (root / "annotation_report.csv").is_file():
            paths.append(Path("annotation_report.csv"))
        destination.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(destination, "x", compression=ZIP_DEFLATED) as archive:
            for relative in sorted(paths):
                source = root / relative
                if source.resolve() != source or not source.is_file():
                    raise ValueError(f"Invalid package file: {source}")
                archive.write(source, relative.as_posix())
        return destination

    @classmethod
    def unpack(cls, archive_path: Path, config: DatasetConfig) -> Path:
        root = Path(config.output_dir).resolve()
        if root.exists():
            raise FileExistsError(f"Dataset already exists: {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        # Chỉ cho phép các đường dẫn nằm trong định dạng package đã quy định.
        with tempfile.TemporaryDirectory(prefix=".dataset-", dir=root.parent) as temp:
            staging = Path(temp) / "lemon"
            staging.mkdir()
            with ZipFile(archive_path) as archive:
                seen = set()
                for member in archive.infolist():
                    name = member.filename
                    relative = PurePosixPath(name)
                    parts = relative.parts
                    if (relative.is_absolute() or ".." in parts or "\\" in name
                            or ":" in name or name in seen or member.is_dir()
                            or stat.S_ISLNK(member.external_attr >> 16)):
                        raise ValueError(f"Unsafe archive member: {name}")
                    seen.add(name)
                    allowed = (name in {"dataset_manifest.csv", "annotation_report.csv"}
                               or (len(parts) == 3 and parts[0] in {"images", "labels"}
                                   and parts[1] in SPLITS
                                   and name == relative.as_posix()
                                   and (relative.suffix.lower() in {".jpg", ".jpeg", ".png"}
                                        if parts[0] == "images" else relative.suffix == ".txt")))
                    if not allowed:
                        raise ValueError(f"Unexpected archive member: {name}")
                    archive.extract(member, staging)
            staged_config = replace(config, output_dir=staging)
            cls.validate(staged_config)
            staging.rename(root)
        # Không đọc lại YAML cũ từ máy Windows.
        return DatasetBuilder(replace(config, output_dir=root)).export_yaml()
