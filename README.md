# AI Conveyor Belt Counter

Hands-on learning project for real-time dual-lane conveyor monitoring with YOLO, ByteTrack and OpenCV. Stage 1 implements video inspection and independent counting logic; it does not yet detect objects automatically.

## Setup (Python 3.10+)

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env # only if .env does not exist
```

Linux/macOS: activate with `source .venv/bin/activate` and use `cp .env.example .env` if needed.

## Stage 1: run

Place a test video at `assets/input.mp4`. Inspect the video and save an annotated first frame:

```sh
python -m src.video --source assets/input.mp4
python -m unittest discover -s tests -v
```

Open `results/preview.jpg`. Adjust `COUNT_LINE_Y` (blank defaults to 65% of height), `LANE_DIVIDER_RATIO`, and `COUNT_DIRECTION` in `.env`. `TRIGGER_BUFFER` is the minimum distance upstream required to arm a track. The counter counts a track once when it crosses in the configured direction, using the interpolated crossing point to choose a lane. It assumes unique track IDs within a video session; ID switches can still cause errors. The video preview currently does not call the counter.

## Next stages

- YOLO inference and segmentation
- ByteTrack integration and annotated video
- Custom dataset and training
- Counting accuracy, FPS and latency evaluation

Reference: [Labellerr hands-on tutorial](https://github.com/Labellerr/Hands-On-Learning-in-Computer-Vision/blob/main/fine-tune%20YOLO%20for%20various%20use%20cases/Multi_Lane_Conveyer_Counting.ipynb). This foundation is an independent implementation.
