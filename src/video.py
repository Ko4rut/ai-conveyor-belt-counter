"""Open a video or camera, inspect its first frame, and preview geometry."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import cv2

from src.config import Settings, project_path


@contextmanager
def open_video(source: str):
    target = int(source) if source.isdecimal() else str(project_path(source))
    capture = cv2.VideoCapture(target)
    try:
        if not capture.isOpened():
            raise OSError(f'Cannot open video source: {source}')
        yield capture
    finally:
        capture.release()


def draw_geometry(frame, line_y: int, divider_x: int):
    result = frame.copy()
    height, width = result.shape[:2]
    cv2.line(result, (0, line_y), (width - 1, line_y), (0, 255, 255), 2)
    cv2.line(result, (divider_x, 0), (divider_x, height - 1), (255, 255, 0), 2)
    cv2.putText(result, 'Lane A', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(result, 'Lane B', (divider_x + 10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return result


def preview(source: str, settings: Settings, output: Path):
    with open_video(source) as capture:
        ok, frame = capture.read()
        if not ok:
            raise OSError('Cannot read first frame')
        height, width = frame.shape[:2]
        line, divider = settings.geometry(width, height)
        fps = capture.get(cv2.CAP_PROP_FPS)
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), draw_geometry(frame, line, divider)):
            raise OSError(f'Cannot write preview: {output}')
    return width, height, fps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', help='Video path or camera index')
    parser.add_argument('--output', default='results/preview.jpg')
    args = parser.parse_args()
    settings = Settings.load()
    output = project_path(args.output)
    width, height, fps = preview(args.source or settings.video_path, settings, output)
    print(f'{width}x{height} | source FPS: {fps:.2f} | preview: {output}')


if __name__ == '__main__':
    main()
