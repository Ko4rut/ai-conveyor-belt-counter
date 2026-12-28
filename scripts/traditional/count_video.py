import argparse
from math import isfinite

from configs.common.counting import CountingConfig
from configs.traditional.marker_suppression import MarkerSuppressionConfig
from src.traditional.counting import TraditionalCountingService


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Traditional CV + shared ByteTrack counting")
    parser.add_argument("video", nargs="?")
    parser.add_argument("output", nargs="?", help="MP4 output (legacy positional syntax)")
    parser.add_argument("--camera", type=int, metavar="INDEX", help="Local camera index")
    parser.add_argument("--output", dest="output_option", help="MP4 output, including camera mode")
    parser.add_argument("--line-y", type=int, required=True)
    parser.add_argument("--trigger-buffer", type=int, required=True)
    parser.add_argument("--belt-divider", type=int, required=True)
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-boxes", action="store_true")
    parser.add_argument("--no-ids", action="store_true")
    parser.add_argument("--show-masks", action="store_true")
    parser.add_argument("--show-centroids", action="store_true")
    parser.add_argument("--marker-method", choices=("local-maxima", "h-maxima"),
                        default="local-maxima", help="Marker extraction method (default: local-maxima)")
    parser.add_argument("--h-maxima-height", type=float, metavar="H",
                        help="Positive H-maxima height in distance pixels (default: 5.0 for h-maxima)")
    parser.add_argument("--h-maxima-backend", choices=("full-frame", "component-crop"),
                        help="H-maxima implementation (default: full-frame)")
    parser.add_argument("--watershed-method", choices=("full-frame", "component-crop"),
                        default="full-frame", help="Watershed backend (component-crop is experimental)")
    args = parser.parse_args(argv)
    if args.marker_method == "h-maxima":
        if args.h_maxima_backend is None:
            args.h_maxima_backend = "full-frame"
        if args.h_maxima_height is None:
            args.h_maxima_height = 5.0
        elif not isfinite(args.h_maxima_height) or args.h_maxima_height <= 0:
            parser.error("--h-maxima-height must be finite and positive")
    else:
        if args.h_maxima_height is not None:
            parser.error("--h-maxima-height requires --marker-method h-maxima")
        if args.h_maxima_backend is not None:
            parser.error("--h-maxima-backend requires --marker-method h-maxima")
    if (args.video is None) == (args.camera is None):
        parser.error("Provide either a video path or --camera INDEX")
    if args.camera is not None and args.camera < 0:
        parser.error("Camera index must be nonnegative")
    if args.output and args.output_option:
        parser.error("Specify output only once")
    args.output = args.output_option or args.output
    if args.no_save:
        if args.output:
            parser.error("--no-save cannot be combined with an output path")
        if not args.show:
            parser.error("--no-save requires --show")
    if not args.show and not args.output:
        parser.error("Enable --show or specify an output path")
    return args


def main() -> None:
    args = parse_args()
    config = CountingConfig(line_y=args.line_y, trigger_buffer=args.trigger_buffer,
                            belt_divider=args.belt_divider)
    source = args.camera if args.camera is not None else args.video
    marker_config = (MarkerSuppressionConfig(h_maxima_height=args.h_maxima_height)
                     if args.marker_method == "h-maxima" else None)
    result = TraditionalCountingService(
        config, marker_suppression_config=marker_config,
        h_maxima_backend=args.h_maxima_backend or "full-frame",
        watershed_method=args.watershed_method).run(
        source, args.output, show=args.show, show_boxes=not args.no_boxes,
        show_ids=not args.no_ids, show_masks=args.show_masks,
        show_centroids=args.show_centroids,
    )
    print(result)


if __name__ == "__main__":
    main()
