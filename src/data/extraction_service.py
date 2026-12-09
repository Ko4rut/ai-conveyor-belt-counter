import csv
from pathlib import Path
from dataclasses import asdict

from configs.extraction import ExtractionConfig

from src.common.video import RawVideoReader
from .extraction.frame_sampler import FrameSampler
from .extraction.frame_extractor import FrameExtractor
from .extraction.model import FrameMetadata


class ExtractionService:
    """
    Điều phối quá trình trích xuất frame từ toàn bộ
    video thô và xuất báo cáo metadata.
    """

    def __init__(self, config: ExtractionConfig):
        self.config = config

        # Khởi tạo các module xử lý
        self.sampler = FrameSampler(config)
        self.extractor = FrameExtractor(config)

    def discover_videos(self) -> list[Path]:
        """
        Tìm toàn bộ video MP4 trong thư mục dữ liệu thô.
        """

        video_dir = Path(self.config.video_dir)

        if not video_dir.is_dir():
            raise FileNotFoundError(
                f"Directory not found: {video_dir}"
            )

        video_paths = sorted(
            path for path in video_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() == ".mp4"
        )

        if not video_paths:
            raise RuntimeError("No videos found")

        return video_paths

    def extract_video(
        self, video_path: Path
    ) -> list[FrameMetadata]:
        """
        Trích xuất các frame được lấy mẫu từ một video.
        """

        with RawVideoReader(str(video_path)) as reader:

            # Đọc thông tin video
            metadata = reader.read_metadata()

            # Xác định các frame cần trích xuất
            indices = self.sampler.sample(metadata)

            # Trích xuất và lưu ảnh
            results = self.extractor.extract(
                reader, indices
            )

        return results

    def export_metadata(
        self, records: list[FrameMetadata]
    ) -> Path:
        """
        Xuất metadata của các frame thành file CSV.
        """

        report_dir = Path(self.config.output_dir).parent

        report_dir.mkdir(parents=True, exist_ok=True)

        report_path = report_dir / "frame_metadata.csv"

        fieldnames = [
            "source_video",
            "frame_index",
            "timestamp_seconds",
            "image_path",
            "width",
            "height"
        ]

        with report_path.open(
            mode="w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames
            )

            writer.writeheader()

            for record in records:

                # Chuyển dataclass thành dictionary
                row = asdict(record)

                # Chuẩn hóa đường dẫn khi lưu CSV
                row["image_path"] = record.image_path.as_posix()

                writer.writerow(row)

        return report_path

    def run(self) -> Path:
        """
        Thực hiện quá trình trích xuất toàn bộ video.
        """

        video_paths = self.discover_videos()

        all_records: list[FrameMetadata] = []
        success_count = 0

        print(f"Found {len(video_paths)} videos")

        for video_path in video_paths:

            print(f"\nExtracting: {video_path.name}")

            try:
                results = self.extract_video(video_path)

                # Gộp metadata của video hiện tại
                # vào danh sách kết quả chung
                all_records.extend(results)

                success_count += 1

                print(
                    f"[SUCCESS] {len(results)} frames"
                )

            except Exception as error:
                print(f"[FAILED] {error}")

        report_path = self.export_metadata(all_records)

        print("\nExtraction completed")
        print(f"Total videos: {len(video_paths)}")
        print(f"Success: {success_count}")
        print(f"Failed: {len(video_paths) - success_count}")
        print(f"Total frames: {len(all_records)}")
        print(f"Report: {report_path}")

        return report_path