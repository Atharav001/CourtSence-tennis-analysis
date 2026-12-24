from functools import cached_property
import os
import pickle

import cv2
import pandas as pd


class BallTracker:
    def __init__(self, model_path):
        self.model_path = model_path

    @cached_property
    def model(self):
        from ultralytics import YOLO
        return YOLO(self.model_path)

    def get_observed_mask(self, ball_positions):
        return [1 in x for x in ball_positions]

    def compute_gap_lengths(self, observed_mask):
        """Return contiguous missed-detection run length at each frame (0 when observed)."""
        n = len(observed_mask)
        gaps = [0] * n
        i = 0
        while i < n:
            if observed_mask[i]:
                i += 1
                continue
            j = i
            while j < n and not observed_mask[j]:
                j += 1
            run_len = j - i
            for k in range(i, j):
                gaps[k] = run_len
            i = j
        return gaps

    def interpolate_ball_positions(self, ball_positions, return_observed_mask=False):
        observed_mask = self.get_observed_mask(ball_positions)
        raw_boxes = [x.get(1, []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(raw_boxes, columns=['x1', 'y1', 'x2', 'y2'])

        # interpolate the missing values
        df_ball_positions = df_ball_positions.interpolate()
        df_ball_positions = df_ball_positions.bfill()

        interpolated = [{1: x} for x in df_ball_positions.to_numpy().tolist()]
        if return_observed_mask:
            return interpolated, observed_mask
        return interpolated

    def get_ball_shot_frames(self, ball_positions):
        ball_positions = [x.get(1, []) for x in ball_positions]
        df_ball_positions = pd.DataFrame(ball_positions, columns=['x1', 'y1', 'x2', 'y2'])

        df_ball_positions['ball_hit'] = 0
        df_ball_positions['mid_y'] = (df_ball_positions['y1'] + df_ball_positions['y2']) / 2
        df_ball_positions['mid_y_rolling_mean'] = df_ball_positions['mid_y'].rolling(
            window=5, min_periods=1, center=False
        ).mean()
        df_ball_positions['delta_y'] = df_ball_positions['mid_y_rolling_mean'].diff()

        minimum_change_frames_for_hit = 25
        for i in range(1, len(df_ball_positions) - int(minimum_change_frames_for_hit * 1.2)):
            negative_position_change = (
                df_ball_positions['delta_y'].iloc[i] > 0
                and df_ball_positions['delta_y'].iloc[i + 1] < 0
            )
            positive_position_change = (
                df_ball_positions['delta_y'].iloc[i] < 0
                and df_ball_positions['delta_y'].iloc[i + 1] > 0
            )

            if negative_position_change or positive_position_change:
                change_count = 0
                for change_frame in range(i + 1, i + int(minimum_change_frames_for_hit * 1.2) + 1):
                    negative_position_change_following_frame = (
                        df_ball_positions['delta_y'].iloc[i] > 0
                        and df_ball_positions['delta_y'].iloc[change_frame] < 0
                    )
                    positive_position_change_following_frame = (
                        df_ball_positions['delta_y'].iloc[i] < 0
                        and df_ball_positions['delta_y'].iloc[change_frame] > 0
                    )

                    if negative_position_change and negative_position_change_following_frame:
                        change_count += 1
                    elif positive_position_change and positive_position_change_following_frame:
                        change_count += 1

                if change_count > minimum_change_frames_for_hit - 1:
                    df_ball_positions.loc[i, 'ball_hit'] = 1

        return df_ball_positions[df_ball_positions['ball_hit'] == 1].index.tolist()

    def get_ball_shot_summary(self, ball_positions, observed_mask, fps=None):
        shot_frames = self.get_ball_shot_frames(ball_positions)
        gap_lengths = self.compute_gap_lengths(observed_mask)
        summary = []
        for frame_idx in shot_frames:
            summary.append({
                "frame": frame_idx,
                "time_s": (frame_idx / fps) if fps else None,
                "observed": observed_mask[frame_idx],
                "gap_length": gap_lengths[frame_idx],
            })
        return summary

    def detect_frames(self, frames, read_from_stub=False, stub_path=None):
        ball_detections = []

        if read_from_stub and stub_path is not None and os.path.isfile(stub_path):
            with open(stub_path, 'rb') as f:
                ball_detections = pickle.load(f)
            return ball_detections

        for frame in frames:
            ball_dict = self.detect_frame(frame)
            ball_detections.append(ball_dict)

        if stub_path is not None:
            os.makedirs(os.path.dirname(stub_path) or '.', exist_ok=True)
            with open(stub_path, 'wb') as f:
                pickle.dump(ball_detections, f)

        return ball_detections

    def detect_frame(self, frame):
        results = self.model.predict(frame, conf=0.15)[0]

        ball_dict = {}
        for box in results.boxes:
            result = box.xyxy.tolist()[0]
            ball_dict[1] = result

        return ball_dict

    def draw_frame_bboxes(self, frame, ball_dict, is_observed=True, is_shot_frame=False):
        color = (0, 255, 255) if is_observed else (0, 165, 255)
        status = "obs" if is_observed else "interp"
        for track_id, bbox in ball_dict.items():
            x1, y1, x2, y2 = bbox
            label = f"Ball {track_id} ({status})"
            if is_shot_frame:
                label += " [HIT]"
            cv2.putText(
                frame,
                label,
                (int(x1), int(y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                color,
                2,
            )
            thickness = 2 if is_observed else 1
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        return frame

    def draw_bboxes(self, video_frames, ball_detections, observed_mask=None, shot_frames=None):
        shot_set = set(shot_frames or [])
        output_video_frames = []
        for idx, (frame, ball_dict) in enumerate(zip(video_frames, ball_detections)):
            is_obs = observed_mask[idx] if observed_mask is not None else True
            output_video_frames.append(
                self.draw_frame_bboxes(frame, ball_dict, is_observed=is_obs, is_shot_frame=(idx in shot_set))
            )
        return output_video_frames
