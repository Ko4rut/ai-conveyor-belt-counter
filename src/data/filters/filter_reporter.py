import csv
from pathlib import Path

from configs.filtering import FilteringConfig
from .model import FilterResult


class FilterReporter:
    """
    Tổng hợp kết quả sàng lọc frame,
    xuất báo cáo CSV và thống kê.
    """

    def __init__(self, config: FilteringConfig):
        self.config = config

    def to_record(self, result: FilterResult) -> dict:
        """
        Chuyển FilterResult thành dictionary
        để phục vụ quá trình ghi CSV.
        """

        frame = result.frame

        return {
            "source_video": frame.source_video,
            "frame_index": frame.frame_index,
            "timestamp_seconds": frame.timestamp_seconds,
            "image_path": frame.image_path.as_posix(),
            "width": frame.width,
            "height": frame.height,

            # Kết quả đánh giá độ mờ
            "blur_score": result.blur_score,
            "blur_threshold": self.config.blur_threshold,

            # Kết quả đánh giá độ tương đồng
            "similarity_score": result.similarity_score,
            "similarity_threshold": (
                self.config.similarity_threshold
            ),

            "reference_image": (
                result.reference_image.as_posix()
                if result.reference_image is not None
                else ""
            ),

            # Cấu hình lọc đang sử dụng
            "enable_blur_filter": (
                self.config.enable_blur_filter
            ),
            "enable_duplicate_filter": (
                self.config.enable_duplicate_filter
            ),

            # Kết quả sàng lọc
            "accepted": result.accepted,
            "reason": result.reason,

            "output_path": (
                result.output_path.as_posix()
                if result.output_path is not None
                else ""
            )
        }

    def export_report(
        self,
        results: list[FilterResult]
    ) -> Path:
        """
        Xuất toàn bộ kết quả sàng lọc thành CSV.
        """

        report_dir = Path(
            self.config.output_dir
        ).parent

        report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = (
            report_dir / "filtering_report.csv"
        )

        fieldnames = [
            "source_video",
            "frame_index",
            "timestamp_seconds",
            "image_path",
            "width",
            "height",
            "blur_score",
            "blur_threshold",
            "similarity_score",
            "similarity_threshold",
            "reference_image",
            "enable_blur_filter",
            "enable_duplicate_filter",
            "accepted",
            "reason",
            "output_path"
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

            for result in results:
                record = self.to_record(result)
                writer.writerow(record)

        return report_path

    def print_summary(
        self,
        results: list[FilterResult]
    ) -> None:
        """
        Thống kê kết quả sàng lọc frame.
        """

        total_count = len(results)

        accepted_count = sum(
            result.accepted
            for result in results
        )

        rejected_count = (
            total_count - accepted_count
        )

        blurry_count = sum(
            not result.accepted
            and result.reason == "blurry"
            for result in results
        )

        duplicate_count = sum(
            not result.accepted
            and result.reason == "duplicate"
            for result in results
        )

        acceptance_rate = (
            accepted_count / total_count * 100
            if total_count > 0
            else 0.0
        )

        print("\nFiltering Summary")
        print("-" * 40)

        print(f"Total evaluated frames: {total_count}")
        print(f"Accepted frames: {accepted_count}")
        print(f"Rejected frames: {rejected_count}")
        print(f"Rejected blurry: {blurry_count}")
        print(f"Rejected duplicates: {duplicate_count}")

        print(
            f"Acceptance rate: {acceptance_rate:.2f}%"
        )

        print("-" * 40)