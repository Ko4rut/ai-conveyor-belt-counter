import argparse
import json
from dataclasses import asdict
from pathlib import Path

from configs.common.counting import CountingConfig
from src.yolo.counting.service import CountingService


def main():
    defaults = CountingConfig()
    parser = argparse.ArgumentParser(description="Count lemons in a video using YOLO and ByteTrack")
    parser.add_argument("--video", type=Path, default=Path("data/raw/videos/lemon_04.mp4"))
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--output", type=Path, default=Path("results/lemon_01_counted.mp4"))
    parser.add_argument("--device", default="cpu", help="cpu or CUDA device index, e.g. 0")
    parser.add_argument("--line-y", type=int, default=defaults.line_y)
    parser.add_argument("--trigger-buffer", type=int, default=defaults.trigger_buffer)
    parser.add_argument("--belt-divider", type=int, default=defaults.belt_divider)
    parser.add_argument("--show", action="store_true", help="Show local OpenCV preview; q stops")
    args = parser.parse_args()

    config = CountingConfig(line_y=args.line_y, trigger_buffer=args.trigger_buffer,
                            belt_divider=args.belt_divider)
    service = CountingService(config, args.weights, device=args.device)
    result = service.run(args.video, args.output, show=args.show)
    print(json.dumps(asdict(result), default=str, indent=2))
    if result.stopped_early:
        print("Stopped by user; counts and video cover only processed frames.")


if __name__ == "__main__":
    main()
