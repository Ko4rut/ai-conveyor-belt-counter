from pathlib import Path

from src.data.inspect_service import InspectService


def main():
    # Xác định thư mục gốc từ vị trí file script.
    project_root = Path(__file__).resolve().parents[1]

    service = InspectService(
        video_dir=project_root / "data" / "raw" / "videos",
        report_dir=project_root / "data" / "inspection"
    )
    service.run()


if __name__ == "__main__":
    main()
