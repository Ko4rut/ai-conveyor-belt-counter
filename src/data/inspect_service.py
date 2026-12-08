import csv
from pathlib import Path

from src.common.video import RawVideoReader
from .raw.raw_previewer import RawVideoPreviewer


class InspectService:
    """Điều phối khảo sát video thô, tạo preview và xuất metadata."""

    def __init__(self, video_dir: str | Path, report_dir: str | Path):
        self.video_dir = Path(video_dir)
        self.report_dir = Path(report_dir)

        # Tái sử dụng previewer cho toàn bộ video.
        self.previewer = RawVideoPreviewer(
            output_dir=self.report_dir / "previews"
        )

    def discover_videos(self) -> list[Path]:
        """Tìm các file MP4 trong thư mục dữ liệu thô."""
        if not self.video_dir.is_dir():
            raise FileNotFoundError(
                f"Directory not found: {self.video_dir}"
            )

        # Sắp xếp theo tên để thứ tự khảo sát luôn nhất quán.
        video_paths = sorted(
            path for path in self.video_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".mp4"
        )

        if not video_paths:
            raise RuntimeError(f"No MP4 videos found: {self.video_dir}")

        return video_paths

    def inspect_video(self, video_path: Path) -> dict:
        """Đọc metadata và tạo ảnh đại diện cho một video."""
        # Context Manager đảm bảo giải phóng VideoCapture khi có lỗi.
        with RawVideoReader(str(video_path)) as reader:
            metadata = reader.read_metadata()
            saved_paths = self.previewer.generate(reader)

        # Chuyển Path thành chuỗi để lưu trong CSV.
        return {
            "filename": metadata.filename,
            "path": metadata.path.as_posix(),
            "width": metadata.width,
            "height": metadata.height,
            "fps": metadata.fps,
            "frame_count": metadata.frame_count,
            "duration_seconds": round(metadata.duration_seconds, 2),
            "preview_count": len(set(saved_paths)),
            "status": "success",
            "error": ""
        }

    def export_report(self, records: list[dict]) -> Path:
        """Xuất các bản ghi khảo sát thành CSV."""
        self.report_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.report_dir / "video_metadata.csv"

        fieldnames = [
            "filename", "path", "width", "height", "fps",
            "frame_count", "duration_seconds", "preview_count",
            "status", "error"
        ]

        # utf-8-sig giúp Excel trên Windows đọc UTF-8 đúng hơn.
        # newline="" tránh tạo dòng trống thừa khi ghi CSV.
        with report_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

        return report_path

    def run(self) -> Path:
        """Khảo sát toàn bộ video và trả về đường dẫn báo cáo."""
        video_paths = self.discover_videos()
        records = []

        print(f"Found {len(video_paths)} videos")

        for video_path in video_paths:
            print(f"Inspecting: {video_path.name}")

            try:
                record = self.inspect_video(video_path)
                records.append(record)
                print(f"[SUCCESS] {record['preview_count']} previews")
            except Exception as error:
                # Một video lỗi không làm gián đoạn các video còn lại.
                # Các cột metadata chưa có sẽ được để trống trong CSV.
                records.append({
                    "filename": video_path.name,
                    "path": video_path.as_posix(),
                    "status": "failed",
                    "error": str(error)
                })
                print(f"[FAILED] {error}")

        report_path = self.export_report(records)

        success_count = sum(
            record["status"] == "success" for record in records
        )
        preview_count = sum(
            record.get("preview_count", 0) for record in records
        )

        print("\nInspection completed")
        print(f"Total: {len(records)}")
        print(f"Success: {success_count}")
        print(f"Failed: {len(records) - success_count}")
        print(f"Previews from successful videos: {preview_count}")
        print(f"Report: {report_path}")

        return report_path
