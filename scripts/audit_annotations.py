from configs.annotation import AnnotationConfig
from configs.dataset import DatasetConfig
from src.data.annotation.annotation_auditor import AnnotationAuditor


def main() -> int:
    result = AnnotationAuditor(AnnotationConfig(), DatasetConfig()).run()
    # Báo cáo vẫn được tạo đầy đủ nếu phát hiện lỗi dữ liệu.
    return 1 if result.error_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
