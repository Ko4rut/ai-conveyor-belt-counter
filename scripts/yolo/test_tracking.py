import cv2

from src.yolo.training.model_loader import ModelLoader
from src.yolo.counting.tracker import ObjectTracker


def main():

    model = ModelLoader.load("weights/best.pt")

    tracker = ObjectTracker(
        model=model,
        device="cpu"
    )

    cap = cv2.VideoCapture(
        "data/raw/videos/lemon_04.mp4"
    )

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    frame_index = 0

    try:
        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            objects, result = tracker.track(frame)

            print(
                f"Frame {frame_index}: "
                f"{len(objects)} tracked objects"
            )

            for obj in objects[:5]:
                print(
                    f"  ID: {obj.track_id} | "
                    f"Center: ({obj.center_x:.1f}, "
                    f"{obj.center_y:.1f}) | "
                    f"Conf: {obj.confidence:.3f}"
                )

            frame_index += 1

            if frame_index >= 20:
                break

    finally:
        cap.release()


if __name__ == "__main__":
    main()