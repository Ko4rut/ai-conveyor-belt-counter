from src.data.raw.raw_reader import RawVideoReader
from src.data.raw.raw_previewer import RawVideoPreviewer


def main():
    video_path = "data/raw/videos/lemon_01.mp4"

    previewer = RawVideoPreviewer(
        output_dir="data/inspection/previews"
    )

    with RawVideoReader(video_path) as reader:
        saved_paths = previewer.generate(reader)

        for path in saved_paths:
            print(f"Saved: {path}")


if __name__ == "__main__":
    main()