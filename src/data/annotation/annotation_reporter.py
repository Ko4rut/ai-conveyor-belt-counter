import csv
from collections import Counter
from pathlib import Path

from .model import AnnotationMatch


class AnnotationReporter:
    """Lưu báo cáo ánh xạ và thống kê số instance đã import."""

    def export_report(self, matches: list[AnnotationMatch], root: Path) -> Path:
        path = root / "annotation_report.csv"
        if path.is_symlink():
            raise ValueError(f"Symlink annotation report: {path}")
        fields = [
            "source_video", "frame_index", "split", "image_path", "label_path",
            "export_image", "export_label", "polygon_count",
            "image_ssim", "image_mae", "status"
        ]
        with path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for match in matches:
                sample = match.sample
                writer.writerow({
                    "source_video": sample.frame.source_video,
                    "frame_index": sample.frame.frame_index,
                    "split": sample.split,
                    "image_path": sample.image_path.as_posix(),
                    "label_path": sample.label_path.as_posix(),
                    "export_image": match.export_image.as_posix(),
                    "export_label": match.export_label.as_posix(),
                    "polygon_count": match.polygon_count,
                    "image_ssim": match.image_ssim,
                    "image_mae": match.image_mae,
                    "status": match.status
                })
        return path

    def print_summary(self, matches: list[AnnotationMatch]) -> None:
        counts = Counter(match.sample.split for match in matches)
        polygons = Counter()
        for match in matches:
            polygons[match.sample.split] += match.polygon_count
        print("\nAnnotation Summary")
        for split in ("train", "val", "test"):
            print(f"{split}: {counts[split]} images, {polygons[split]} polygons")
        print(f"Total: {len(matches)} images, {sum(polygons.values())} polygons")
        print(f"Min image SSIM: {min(m.image_ssim for m in matches):.4f}")
        print(f"Max image MAE: {max(m.image_mae for m in matches):.4f}")
