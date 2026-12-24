
# CourtSence-tennis-analysis

## Introduction
This project analyzes Tennis players in a video to measure their speed, ball shot speed and number of shots. This project will detect players and the tennis ball using YOLO and also utilizes CNNs to extract court keypoints. This hands on project is perfect for polishing your machine learning, and computer vision skills. 

## Original and analyzed video

**Left: original footage · Right: fresh YOLO detections and match stats**

![Synchronized replay of the same rally, with the original footage on the left and player tracks, ball positions, mini court and speed estimates on the right](output_videos/rally-comparison.gif)

[Watch the full-resolution original](input_videos/input_video.mp4) · [Watch the full-resolution analysis](output_videos/fresh-detections.mp4)

Both runs analyzed the same 214 frames at 1920 × 1080 and 30 fps. The fresh run recomputed both player and ball detections. Yellow ball boxes show direct detections. Orange boxes show estimated positions between detections.

| Result | Bundled detection cache | Fresh YOLO run |
|---|---:|---:|
| Frames with a ball detection | 94 / 214 (43.9%) | 96 / 214 (44.9%) |
| Frames with an estimated ball position | 120 | 118 |
| Candidate hits | 5 | 5 |
| Candidates with a direct ball detection | 2 | 3 |

Both runs flagged frames **11, 58, 95, 131 and 182** (zero-based). Fresh inference added ball detections at frames 90 and 95 and retained every previously detected frame. Across the 94 shared frames, ball centers shifted by a median of 0.08 pixels and a maximum of 0.36 pixels. Frame 95 now has a direct observation. Frames 58 and 131 still fall in gaps of four and seven frames. Candidate hits and on-screen speeds are estimates.

Run the bundled clip from the project root with the cache or recompute both detectors. The fresh run needs the YOLO player weights and the tracking dependency `lap`.

```sh
python3 main.py --output output_videos/cached.avi
python3 main.py --no-cache --output output_videos/fresh.avi
```

## Models Used
* YOLO v8 for player detection
* Fine Tuned YOLO for tennis ball detection
* Court Key point extraction

* Trained YOLOV5 model: https://drive.google.com/file/d/1UZwiG1jkWgce9lNhxJ2L0NVjX1vGM05U/view?usp=sharing
* Trained tennis court key point model: https://drive.google.com/file/d/1QrTOF1ToQ4plsSZbkBs3zOLkVt3MBlta/view?usp=sharing

## Training
* Tennis ball detetcor with YOLO: training/tennis_ball_detector_training.ipynb
* Tennis court keypoint with Pytorch: training/tennis_court_keypoints_training.ipynb

## Requirements
* python3.8
* ultralytics
* pytroch
* pandas
* numpy 
* opencv
