# CourtSence-tennis-analysis

CourtSence follows two players and a tennis ball through a rally, projects their positions onto a mini court, and estimates movement speeds between candidate hits.

## Original and analyzed video

**Original footage on the left · Fresh YOLO detections on the right**

![Synchronized replay of the original rally and the analysis with player tracks, ball positions and speed estimates](output_videos/rally-comparison.gif)

[Watch the original video](input_videos/input_video.mp4) · [Watch the annotated video at full resolution](output_videos/fresh-detections.mp4)

## Development stages and technologies

| Stage | Implementation |
|---|---|
| 1. Track the players and ball | Ultralytics YOLOv8x tracks people across frames. A fine-tuned YOLOv5-family detector locates the ball. Detection caches let later stages run independently of YOLO. |
| 2. Locate the court | A PyTorch and torchvision ResNet-50 predicts 14 court keypoints. The training notebook replaces the final layer with 28 outputs and uses mean squared error and Adam. The pipeline checks for camera cuts and drift so it can update the court mapping. |
| 3. Build trajectories | The tracker uses proximity to court keypoints across the clip to select two player tracks. pandas fills missing positions. The video distinguishes observed ball positions in yellow from estimated ones in orange. |
| 4. Identify candidate hits | The pipeline smooths the ball’s vertical position and looks for sustained direction changes. It reports the frame, timestamp and detection gap for each candidate. |
| 5. Estimate speeds and render | Court dimensions and player-height estimates provide a scale for the mini court. Projected displacement and elapsed time give average speeds between successive candidate hits. OpenCV writes the annotated video frame by frame at the source frame rate. |

## Performance benchmark

The comparison uses the same 214-frame rally at 1920 × 1080 and 30 fps. One run loaded the bundled player and ball detections. The other ran both YOLO detectors from scratch.

| Metric | Cached detections | Fresh detections |
|---|---:|---:|
| Frames with a direct ball detection | 94 / 214 (43.9%) | 96 / 214 (44.9%) |
| Frames requiring an estimated ball position | 120 | 118 |
| Candidate hits | 5 | 5 |
| Candidates with a direct ball detection | 2 | 3 |

Both runs flagged frames **11, 58, 95, 131 and 182** (counting from zero). Fresh inference added observations at frames 90 and 95. Across the 94 shared detections, the ball center shifted by a median of 0.08 pixels and a maximum of 0.36 pixels. Frame 131 falls in a seven-frame detection gap in both runs.

These figures measure coverage and repeatability on one clip. Hit accuracy requires labeled racket contacts. The speed overlay estimates displacement between hits and has not been validated against radar or player telemetry.

## Run the analysis

From the project root, retrieve the Git LFS ball weights and install the Python dependencies in your environment:

```sh
git lfs pull
python -m pip install torch torchvision ultralytics lap opencv-python pandas numpy
```

To render the bundled clip using its saved detections:

```sh
python main.py --output output_videos/cached.avi
```

To recompute both detectors, use the command below. Fresh player tracking requires the YOLOv8x weights. Use `--input path/to/clip.mp4` to select a different video.

```sh
python main.py --no-cache --output output_videos/fresh.avi
```

## Project resources and study material

- **Ball detection.** The dataset export credits Viren Dhanwani’s tennis-ball detection project and lists 578 images with YOLO-format annotations under CC BY 4.0. [Dataset source](https://universe.roboflow.com/viren-dhanwani/tennis-ball-detection) · [Dataset credit](training/tennis-ball-detection-6/README.dataset.txt) · [Training notebook](training/tennis_ball_detector_training.ipynb)
- **Court geometry.** The court notebook shows the ResNet-50 regression head, loss, optimizer and training procedure for predicting court coordinates. [Court keypoint notebook](training/tennis_court_keypoints_training.ipynb)
- **Shot detection.** The exploratory notebook accompanies the trajectory analysis used to identify changes in ball direction. [Ball analysis notebook](analysis/ball_analysis.ipynb)
- **Model checkpoints.** The original project documentation links these trained weights. [Ball detector weights](https://drive.google.com/file/d/1UZwiG1jkWgce9lNhxJ2L0NVjX1vGM05U/view?usp=sharing) · [Court keypoint weights](https://drive.google.com/file/d/1QrTOF1ToQ4plsSZbkBs3zOLkVt3MBlta/view?usp=sharing)
