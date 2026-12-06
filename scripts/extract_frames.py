from configs.extraction import ExtractionConfig
from src.data.extraction_service import ExtractionService


def main():
    config = ExtractionConfig()

    service = ExtractionService(config)

    service.run()


if __name__ == "__main__":
    main()