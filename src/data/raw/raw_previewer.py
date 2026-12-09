from pathlib import Path

import cv2

from src.common.video import RawVideoReader


class RawVideoPreviewer:
    """
    Trích xuất và lưu các frame đại diện của video
    để phục vụ quá trình khảo sát dữ liệu thô.
    """

    def __init__(
        self,
        output_dir: str | Path,
        positions: tuple[float, ...] = (0.1, 0.5, 0.9)
    ):
        # Chuyển đường dẫn dạng str thành đối tượng Path
        self.output_dir = Path(output_dir)

        # Vị trí lấy mẫu theo tỷ lệ độ dài video
        # Mặc định: 10%, 50% và 90%
        self.positions = positions

    def select_frame_indices(
        self, frame_count: int
    ) -> list[int]:
        """
        Tính index của các frame cần trích xuất
        dựa trên tổng số frame và vị trí lấy mẫu.
        """

        # Kiểm tra video có frame hay không
        if frame_count <= 0:
            raise ValueError("Invalid frame count")

        # Kiểm tra vị trí lấy mẫu thuộc khoảng [0, 1]
        for p in self.positions:
            if p < 0 or p > 1:
                raise ValueError("Invalid preview positions")

        # Frame index bắt đầu từ 0 nên phải trừ 1.
        # Ví dụ: 577 frame có index từ 0 đến 576.
        # round() làm tròn kết quả thành số nguyên.
        return [
            round((frame_count - 1) * position)
            for position in self.positions
        ]

    def generate(
        self, reader: RawVideoReader
    ) -> list[Path]:
        """
        Trích xuất và lưu các frame đại diện của video.

        Args:
            reader: RawVideoReader đã được mở.

        Returns:
            Danh sách đường dẫn các ảnh đã lưu.
        """

        # Đọc metadata của video
        metadata = reader.read_metadata()

        # Tạo đường dẫn thư mục riêng cho từng video.
        # stem: lấy tên file không bao gồm phần mở rộng.
        # Ví dụ: lemon_01.mp4 -> lemon_01
        # Toán tử / của Path dùng để nối đường dẫn.
        video_dir = (
            self.output_dir / metadata.path.stem
        )

        # parents=True: tạo cả thư mục cha nếu chưa có.
        # exist_ok=True: không báo lỗi nếu thư mục đã tồn tại.
        video_dir.mkdir(parents=True, exist_ok=True)

        # Xác định các frame cần trích xuất
        indices = self.select_frame_indices(
            metadata.frame_count
        )

        # Danh sách lưu đường dẫn các ảnh đã tạo
        saved_paths = []

        for index in indices:
            # Đọc frame dưới dạng NumPy Array
            frame = reader.read_frame(index)

            # Định dạng index thành ít nhất 6 chữ số.
            # Ví dụ: 58 -> frame_000058.jpg
            output_path = (
                video_dir / f"frame_{index:06d}.jpg"
            )

            # Lưu frame thành file ảnh JPG.
            # imwrite() trả về True nếu lưu thành công.
            success = cv2.imwrite(
                str(output_path), frame
            )

            # Xử lý trường hợp không lưu được ảnh
            if not success:
                raise RuntimeError(
                    f"Cannot save frame: {output_path}"
                )

            # Ghi nhận đường dẫn ảnh đã lưu thành công
            saved_paths.append(output_path)

        return saved_paths