import cv2

from configs.common.counting import CountingConfig
from src.yolo.training.model_loader import ModelLoader
from src.yolo.counting.tracker import ObjectTracker
from src.common.counting.counter import TriggerZoneCounter
from src.yolo.counting.visualizer import CountingVisualizer


def main():

    model = ModelLoader.load("weights/best.pt")

    config = CountingConfig()

    tracker = ObjectTracker(
        model=model,
        device="cpu"
    )

    counter = TriggerZoneCounter(config)

    visualizer = CountingVisualizer()

    cap = cv2.VideoCapture(
        "data/raw/videos/lemon_01.mp4"
    )

    if not cap.isOpened():
        raise RuntimeError("Cannot open video")

    try:
        while cap.isOpened():

            success, frame = cap.read()

            if not success:
                break

            # Tracking.
            objects, result = tracker.track(frame)

            # Counting.
            counter.update(objects)

            # Visualization.
            display_frame = visualizer.render(
                frame,
                result,
                counter
            )

            # Resize chỉ để hiển thị vừa màn hình.
            preview = cv2.resize(
                display_frame,
                (432, 768)
            )

            cv2.imshow("Lemon Counting", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Belt A: {counter.count_a}")
    print(f"Belt B: {counter.count_b}")
    print(f"Total: {counter.total}")


if __name__ == "__main__":
    main()