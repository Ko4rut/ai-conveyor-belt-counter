import csv
import shutil
from pathlib import Path

import cv2

from configs.filtering import FilteringConfig

from .extraction.model import FrameMetadata
from .filters.model import FilterResult
from .filters.frame_filter import FrameFilter
from .filters.filter_reporter import FilterReporter


class FilteringService:
    """
    Điều phối toàn bộ quá trình sàng lọc frame
    và xuất dữ liệu phục vụ gán nhãn.
    """

    def __init__(self, config: FilteringConfig):
        self.config = config

        # Khởi tạo module sàng lọc.
        self.frame_filter = FrameFilter(config)

        # Khởi tạo module báo cáo.
        self.reporter = FilterReporter(config)

    def load_metadata(self) -> list[FrameMetadata]:
        """
        Đọc file CSV và khôi phục danh sách
        FrameMetadata từ giai đoạn Extraction.
        """

        metadata_path = Path(self.config.metadata_path)

        if not metadata_path.is_file():
            raise FileNotFoundError(
                f"Metadata file not found: {metadata_path}"
            )

        frames: list[FrameMetadata] = []

        with metadata_path.open(
            mode="r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                frame = FrameMetadata(
                    source_video=row["source_video"],
                    frame_index=int(row["frame_index"]),
                    timestamp_seconds=float(
                        row["timestamp_seconds"]
                    ),
                    image_path=Path(row["image_path"]),
                    width=int(row["width"]),
                    height=int(row["height"])
                )

                frames.append(frame)

        if not frames:
            raise RuntimeError("No frame metadata found")

        # Sắp xếp theo video và thứ tự xuất hiện.
        frames.sort(
            key=lambda frame: (
                frame.source_video,
                frame.frame_index
            )
        )

        return frames

    def evaluate_frame(
        self,
        frame: FrameMetadata
    ) -> FilterResult:
        """
        Đọc ảnh và thực hiện quá trình đánh giá frame.
        """

        image = cv2.imread(str(frame.image_path))

        if image is None:
            raise RuntimeError(
                f"Cannot read image: {frame.image_path}"
            )

        result = self.frame_filter.filter_frame(
            frame,
            image
        )

        return result

    def save_accepted_frames(
        self,
        results: list[FilterResult]
    ) -> None:
        """
        Sao chép những ảnh được chấp nhận
        vào thư mục dữ liệu sau sàng lọc.
        """

        output_dir = Path(self.config.output_dir)
        input_dir = Path(self.config.input_dir)

        # Không cho phép lưu đè vào thư mục ảnh gốc.
        if output_dir.resolve() == input_dir.resolve():
            raise ValueError(
                "Input and output directories must differ"
            )

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        accepted_results = [
            result for result in results
            if result.accepted
        ]

        expected_names = {
            result.frame.image_path.name
            for result in accepted_results
        }

        # Kiểm tra tên ảnh có bị trùng hay không.
        if len(expected_names) != len(accepted_results):
            raise RuntimeError("Duplicate output filenames")

        # Kiểm tra ảnh dư từ lần chạy trước.
        stale_images = [
            path for path in output_dir.iterdir()
            if path.is_file()
            and path.suffix.lower() in {
                ".jpg", ".jpeg", ".png"
            }
            and path.name not in expected_names
        ]

        if stale_images:
            raise RuntimeError(
                "Output directory contains stale images. "
                "Clear it or use a new output directory."
            )

        for result in accepted_results:

            source_path = result.frame.image_path

            output_path = output_dir / source_path.name

            # Sao chép ảnh, không thay đổi ảnh nguồn.
            shutil.copy2(source_path, output_path)

            # Cập nhật đường dẫn ảnh đầu ra.
            result.output_path = output_path

    def run(self) -> Path:
        """
        Thực hiện toàn bộ quá trình sàng lọc.
        """

        # Reset trạng thái từ lần chạy trước.
        self.frame_filter.reset()

        frames = self.load_metadata()

        results: list[FilterResult] = []

        print(f"Found {len(frames)} frames")

        # Đánh giá toàn bộ frame.
        for index, frame in enumerate(frames, start=1):

            result = self.evaluate_frame(frame)

            results.append(result)

            similarity = (
                f"{result.similarity_score:.4f}"
                if result.similarity_score is not None
                else "N/A"
            )

            print(
                f"[{index}/{len(frames)}] "
                f"{frame.image_path.name} | "
                f"Blur: {result.blur_score:.2f} | "
                f"SSIM: {similarity} | "
                f"Accepted: {result.accepted} | "
                f"Reason: {result.reason}"
            )

        # Lưu ảnh đã vượt qua bước sàng lọc.
        self.save_accepted_frames(results)

        # Xuất báo cáo kết quả.
        report_path = self.reporter.export_report(
            results
        )

        # In thống kê.
        self.reporter.print_summary(results)

        print(f"Report: {report_path}")

        return report_path