from configs.filtering import FilteringConfig
from src.data.filtering_service import FilteringService


def main() -> None:
    # Khởi tạo cấu hình sàng lọc.
    config = FilteringConfig()

    # Khởi tạo service xử lý.
    service = FilteringService(config)

    # Thực hiện quá trình sàng lọc.
    service.run()


if __name__ == "__main__":
    main()