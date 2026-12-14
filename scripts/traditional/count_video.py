import argparse

from configs.common.counting import CountingConfig
from src.traditional.counting import TraditionalCountingService


def main() -> None:
    parser = argparse.ArgumentParser(description="Traditional CV + shared ByteTrack counting")
    parser.add_argument("video")
    parser.add_argument("output")
    parser.add_argument("--line-y", type=int, required=True)
    parser.add_argument("--trigger-buffer", type=int, required=True)
    parser.add_argument("--belt-divider", type=int, required=True)
    args = parser.parse_args()
    config = CountingConfig(line_y=args.line_y, trigger_buffer=args.trigger_buffer,
                            belt_divider=args.belt_divider)
    result = TraditionalCountingService(config).run(args.video, args.output)
    print(result)


if __name__ == "__main__":
    main()
