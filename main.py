import argparse
from copy import deepcopy
import os
import pickle

import cv2
import pandas as pd

import constants
from court_line_detector import CourtLineDetector
from mini_court import MiniCourt
from trackers import BallTracker, PlayerTracker
from utils import (
    compute_model_fingerprint,
    compute_video_fingerprint,
    convert_pixel_distance_to_meters,
    draw_frame_player_stats,
    iter_video_frames,
    measure_distance,
    read_first_frame,
    resolve_or_load_cache,
    write_cache_metadata,
)


def _get_or_compute_detections(
    input_video_path,
    video_fp,
    video_meta,
    player_tracker,
    ball_tracker,
    player_model_fp,
    ball_model_fp,
    use_cache=True,
):
    frame_count = video_meta["frame_count"]
    is_default_input = os.path.abspath(input_video_path) == os.path.abspath("input_videos/input_video.mp4")

    player_detections = None
    ball_detections = None
    player_stub_target = None
    ball_stub_target = None

    if use_cache:
        player_detections, player_stub_target = resolve_or_load_cache(
            "tracker_stubs/player_detections.pkl",
            video_fp,
            player_model_fp,
            frame_count,
            input_video_path,
            player_tracker.model_path,
            allow_legacy_migration=is_default_input,
        )
        ball_detections, ball_stub_target = resolve_or_load_cache(
            "tracker_stubs/ball_detections.pkl",
            video_fp,
            ball_model_fp,
            frame_count,
            input_video_path,
            ball_tracker.model_path,
            allow_legacy_migration=is_default_input,
        )
    else:
        _, player_stub_target = resolve_or_load_cache(
            "tracker_stubs/player_detections.pkl",
            video_fp,
            player_model_fp,
            frame_count,
            input_video_path,
            player_tracker.model_path,
            allow_legacy_migration=False,
        )
        _, ball_stub_target = resolve_or_load_cache(
            "tracker_stubs/ball_detections.pkl",
            video_fp,
            ball_model_fp,
            frame_count,
            input_video_path,
            ball_tracker.model_path,
            allow_legacy_migration=False,
        )
        player_detections = None
        ball_detections = None

    if player_detections is not None:
        print(f"Loaded player detections from cache: {player_stub_target}")
    if ball_detections is not None:
        print(f"Loaded ball detections from cache: {ball_stub_target}")

    if player_detections is None or ball_detections is None:
        need_players = player_detections is None
        need_ball = ball_detections is None
        if need_players:
            player_detections = []
        if need_ball:
            ball_detections = []

        for _, frame in iter_video_frames(input_video_path):
            if need_players:
                player_detections.append(player_tracker.detect_frame(frame))
            if need_ball:
                ball_detections.append(ball_tracker.detect_frame(frame))

        if need_players:
            os.makedirs(os.path.dirname(player_stub_target) or ".", exist_ok=True)
            with open(player_stub_target, "wb") as f:
                pickle.dump(player_detections, f)
            write_cache_metadata(
                player_stub_target,
                video_fp,
                player_model_fp,
                frame_count,
                input_video_path,
                player_tracker.model_path,
            )
            print(f"Saved fingerprinted player cache: {player_stub_target}")

        if need_ball:
            os.makedirs(os.path.dirname(ball_stub_target) or ".", exist_ok=True)
            with open(ball_stub_target, "wb") as f:
                pickle.dump(ball_detections, f)
            write_cache_metadata(
                ball_stub_target,
                video_fp,
                ball_model_fp,
                frame_count,
                input_video_path,
                ball_tracker.model_path,
            )
            print(f"Saved fingerprinted ball cache: {ball_stub_target}")

    if len(player_detections) != frame_count or len(ball_detections) != frame_count:
        raise ValueError("Detection caches must match the number of decoded video frames")

    return player_detections, ball_detections


def _convert_segments_to_mini_court(mini_court, player_detections, ball_detections, court_segments, frame_count):
    if len(court_segments) == 1:
        return mini_court.convert_bounding_boxes_to_mini_court_coordinates(
            player_detections, ball_detections, court_segments[0][1]
        )

    player_mini = [None] * frame_count
    ball_mini = [None] * frame_count
    for seg_idx, (start_frame, keypoints) in enumerate(court_segments):
        end_frame = court_segments[seg_idx + 1][0] if seg_idx + 1 < len(court_segments) else frame_count
        p_seg, b_seg = mini_court.convert_bounding_boxes_to_mini_court_coordinates(
            player_detections[start_frame:end_frame],
            ball_detections[start_frame:end_frame],
            keypoints,
        )
        player_mini[start_frame:end_frame] = p_seg
        ball_mini[start_frame:end_frame] = b_seg
    return player_mini, ball_mini


def _compute_player_stats_df(
    ball_shot_frames,
    fps,
    frame_count,
    mini_court,
    player_mini_court_detections,
    ball_mini_court_detections,
):
    player_stats_data = [{
        'frame_num': 0,
        'player_1_number_of_shots': 0,
        'player_1_total_shot_speed': 0.0,
        'player_1_last_shot_speed': 0.0,
        'player_1_total_player_speed': 0.0,
        'player_1_last_player_speed': 0.0,
        'player_2_number_of_shots': 0,
        'player_2_total_shot_speed': 0.0,
        'player_2_last_shot_speed': 0.0,
        'player_2_total_player_speed': 0.0,
        'player_2_last_player_speed': 0.0,
    }]

    for ball_shot_ind in range(len(ball_shot_frames) - 1):
        start_frame = ball_shot_frames[ball_shot_ind]
        end_frame = ball_shot_frames[ball_shot_ind + 1]
        ball_shot_time_in_seconds = (end_frame - start_frame) / fps
        if ball_shot_time_in_seconds <= 0:
            continue

        distance_covered_by_ball_pixels = measure_distance(
            ball_mini_court_detections[start_frame][1],
            ball_mini_court_detections[end_frame][1],
        )
        distance_covered_by_ball_meters = convert_pixel_distance_to_meters(
            distance_covered_by_ball_pixels,
            constants.DOUBLE_LINE_WIDTH,
            mini_court.get_width_of_mini_court(),
        )
        speed_of_ball_shot = distance_covered_by_ball_meters / ball_shot_time_in_seconds * 3.6

        player_positions = player_mini_court_detections[start_frame]
        if not player_positions:
            continue
        player_shot_ball = min(
            player_positions.keys(),
            key=lambda player_id: measure_distance(
                player_positions[player_id],
                ball_mini_court_detections[start_frame][1],
            ),
        )

        opponent_player_id = 1 if player_shot_ball == 2 else 2
        speed_of_opponent = 0.0
        if (
            opponent_player_id in player_mini_court_detections[start_frame]
            and opponent_player_id in player_mini_court_detections[end_frame]
        ):
            distance_covered_by_opponent_pixels = measure_distance(
                player_mini_court_detections[start_frame][opponent_player_id],
                player_mini_court_detections[end_frame][opponent_player_id],
            )
            distance_covered_by_opponent_meters = convert_pixel_distance_to_meters(
                distance_covered_by_opponent_pixels,
                constants.DOUBLE_LINE_WIDTH,
                mini_court.get_width_of_mini_court(),
            )
            speed_of_opponent = distance_covered_by_opponent_meters / ball_shot_time_in_seconds * 3.6

        current_player_stats = deepcopy(player_stats_data[-1])
        current_player_stats['frame_num'] = start_frame
        current_player_stats[f'player_{player_shot_ball}_number_of_shots'] += 1
        current_player_stats[f'player_{player_shot_ball}_total_shot_speed'] += speed_of_ball_shot
        current_player_stats[f'player_{player_shot_ball}_last_shot_speed'] = speed_of_ball_shot

        current_player_stats[f'player_{opponent_player_id}_total_player_speed'] += speed_of_opponent
        current_player_stats[f'player_{opponent_player_id}_last_player_speed'] = speed_of_opponent

        player_stats_data.append(current_player_stats)

    player_stats_data_df = pd.DataFrame(player_stats_data)
    frames_df = pd.DataFrame({'frame_num': list(range(frame_count))})
    player_stats_data_df = pd.merge(frames_df, player_stats_data_df, on='frame_num', how='left')
    player_stats_data_df = player_stats_data_df.ffill()

    player_stats_data_df['player_1_average_shot_speed'] = (
        player_stats_data_df['player_1_total_shot_speed'] / player_stats_data_df['player_1_number_of_shots']
    ).fillna(0.0)
    player_stats_data_df['player_2_average_shot_speed'] = (
        player_stats_data_df['player_2_total_shot_speed'] / player_stats_data_df['player_2_number_of_shots']
    ).fillna(0.0)
    player_stats_data_df['player_1_average_player_speed'] = (
        player_stats_data_df['player_1_total_player_speed'] / player_stats_data_df['player_2_number_of_shots']
    ).fillna(0.0)
    player_stats_data_df['player_2_average_player_speed'] = (
        player_stats_data_df['player_2_total_player_speed'] / player_stats_data_df['player_1_number_of_shots']
    ).fillna(0.0)
    return player_stats_data_df


def main(output_path="output_videos/output_video.avi", input_video_path="input_videos/input_video.mp4", use_cache=True):
    # Pass 1: Video metadata & fingerprints (no full-video decode in RAM)
    video_fp, video_meta = compute_video_fingerprint(input_video_path)
    fps = video_meta["fps"]
    frame_count = video_meta["frame_count"]
    width = video_meta["width"]
    height = video_meta["height"]
    print(f"Input: {input_video_path} ({frame_count} frames, {fps:.2f} fps, {width}x{height}, fp={video_fp[:12]})")

    player_model_path = 'yolov8x'
    ball_model_path = 'models/yolo5_last.pt'
    player_tracker = PlayerTracker(model_path=player_model_path)
    ball_tracker = BallTracker(model_path=ball_model_path)

    player_model_fp = compute_model_fingerprint(player_model_path)
    ball_model_fp = compute_model_fingerprint(ball_model_path)

    player_detections, ball_detections = _get_or_compute_detections(
        input_video_path,
        video_fp,
        video_meta,
        player_tracker,
        ball_tracker,
        player_model_fp,
        ball_model_fp,
        use_cache=use_cache,
    )

    # Court Line Detector model + camera cut/drift detection
    court_model_path = "models/keypoints_model.pth"
    court_line_detector = CourtLineDetector(court_model_path)
    court_segments, cut_frames, drift_frames = court_line_detector.predict_with_cut_detection(
        iter_video_frames(input_video_path)
    )
    if cut_frames or drift_frames:
        print(f"Court recalibration flagged: cuts={cut_frames}, drift={drift_frames}")
    else:
        print("Court calibration: 0 camera cuts detected (single static segment)")

    # Choose players across clip, map to stable IDs 1 & 2, and interpolate gaps
    player_detections = player_tracker.choose_and_filter_players(court_segments[0][1], player_detections)

    # Interpolate ball positions and keep observed vs interpolated mask
    ball_detections, ball_observed_mask = ball_tracker.interpolate_ball_positions(
        ball_detections, return_observed_mask=True
    )

    # Detect ball shots and print baseline summary with gap lengths
    ball_shot_summary = ball_tracker.get_ball_shot_summary(ball_detections, ball_observed_mask, fps=fps)
    ball_shot_frames = [item["frame"] for item in ball_shot_summary]
    shot_frame_set = set(ball_shot_frames)
    print(f"Candidate ball hits ({len(ball_shot_summary)}):")
    for item in ball_shot_summary:
        kind = "observed" if item["observed"] else "interpolated"
        print(
            f"  frame {item['frame']:>3d} ({item['time_s']:.2f}s): "
            f"{kind:<12s} | gap_length={item['gap_length']}"
        )

    # MiniCourt & coordinate projection
    first_frame = read_first_frame(input_video_path)
    mini_court = MiniCourt(first_frame)
    player_mini_court_detections, ball_mini_court_detections = _convert_segments_to_mini_court(
        mini_court, player_detections, ball_detections, court_segments, frame_count
    )

    player_stats_data_df = _compute_player_stats_df(
        ball_shot_frames,
        fps,
        frame_count,
        mini_court,
        player_mini_court_detections,
        ball_mini_court_detections,
    )
    stats_records = player_stats_data_df.to_dict(orient="records")

    # Pass 2: Streaming frame-by-frame rendering (1 frame in RAM at a time)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'MJPG')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not out.isOpened():
        raise OSError(f"Could not open video output {output_path}")

    cut_or_drift_set = set(cut_frames) | set(drift_frames)
    seg_idx = 0
    try:
        for frame_idx, frame in iter_video_frames(input_video_path):
            while seg_idx + 1 < len(court_segments) and frame_idx >= court_segments[seg_idx + 1][0]:
                seg_idx += 1
            active_keypoints = court_segments[seg_idx][1]

            player_tracker.draw_frame_bboxes(frame, player_detections[frame_idx])
            ball_tracker.draw_frame_bboxes(
                frame,
                ball_detections[frame_idx],
                is_observed=ball_observed_mask[frame_idx],
                is_shot_frame=(frame_idx in shot_frame_set),
            )
            court_line_detector.draw_keypoints(frame, active_keypoints)
            frame = mini_court.draw_frame_mini_court(
                frame,
                player_mini_court_detections[frame_idx],
                ball_mini_court_detections[frame_idx],
            )
            frame = draw_frame_player_stats(frame, stats_records[frame_idx])

            cv2.putText(frame, f"Frame: {frame_idx}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            if frame_idx in cut_or_drift_set:
                cv2.putText(
                    frame,
                    "CAMERA CUT - RECALIBRATED",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            out.write(frame)
    finally:
        out.release()

    print(f"Saved rendered video to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze a tennis video clip")
    parser.add_argument("--input", default="input_videos/input_video.mp4", help="Input video file")
    parser.add_argument("--output", default="output_videos/output_video.avi", help="Destination AVI file")
    parser.add_argument("--no-cache", action="store_true", help="Ignore cached detections and run fresh inference")
    args = parser.parse_args()
    main(output_path=args.output, input_video_path=args.input, use_cache=not args.no_cache)
