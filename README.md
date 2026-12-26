# CourtSence | Tennis Rally Analysis

CourtSence turns a tennis clip into an annotated replay. Follow both players in the camera view, see their positions on a scaled mini court, and inspect the ball’s trajectory around each candidate hit.

## Rally replay

**Left · Original input** &emsp; **Right · Model predictions and speed estimates**

![Synchronized side-by-side replay of a tennis rally. The right panel overlays player tracks, ball detections, court keypoints, a mini court and speed estimates.](output_videos/rally-comparison.gif)

[Watch the original input](input_videos/input_video.mp4) · [Watch the final output in 1080p](output_videos/fresh-detections.mp4)

Yellow boxes mark frames where the detector found the ball. Orange boxes show where its position was estimated between observations. The speed panel uses projected distance and elapsed time between successive candidate hits to estimate ball and player speeds.

## Results on the demo clip

The rally spans **214 frames at 30 fps**. Both the saved detections and a fresh model run flagged five candidate hits, at frames **11, 58, 95, 131 and 182**.

| Observation | Saved detections | Fresh predictions |
|---|---:|---:|
| Frames with a direct ball detection | 94 (43.9%) | 96 (44.9%) |
| Frames with an estimated ball position | 120 | 118 |
| Candidate hits with a direct ball detection | 2 of 5 | 3 of 5 |

Frame 95 shows the difference between the runs. Both flagged a change in the ball’s vertical direction there, but only the fresh run detected the ball in that frame. Confirming racket contact requires visual review.

## Technology

| Component | Role |
|---|---|
| Ultralytics YOLOv8x | Tracks people across frames. Their positions relative to the court identify the two players. |
| Fine-tuned YOLOv5-family detector | Locates the tennis ball in individual frames. |
| PyTorch and torchvision | Run a ResNet-50 model that predicts 14 court keypoints for the mini-court projection. |
| pandas and NumPy | Represent trajectories, fill gaps in detections, and calculate movement statistics. |
| OpenCV | Reads the source footage and renders overlays at the original frame rate. |

## Run locally

From the project root, fetch the model weights with Git LFS and install the dependencies in your Python environment.

```sh
git lfs pull
python -m pip install torch torchvision ultralytics lap opencv-python pandas numpy
```

Replay the bundled clip using its saved detections:

```sh
python main.py --output output_videos/cached.avi
```

Run fresh player and ball detection on a clip of your choice. The player tracker requires YOLOv8x weights.

```sh
python main.py --input path/to/rally.mp4 --no-cache --output output_videos/rally.avi
```
