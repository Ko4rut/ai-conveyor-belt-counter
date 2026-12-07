class ModelLoader:
    """Chỉ nạp YOLO khi thực sự cần train hoặc evaluate."""

    @staticmethod
    def load(weights):
        from ultralytics import YOLO

        model = YOLO(str(weights), task="segment")
        if model.task != "segment":
            raise ValueError("Expected a YOLO instance segmentation model")
        return model
