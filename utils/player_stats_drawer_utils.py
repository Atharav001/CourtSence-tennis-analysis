import cv2
import numpy as np


def draw_frame_player_stats(frame, row):
    player_1_shot_speed = row['player_1_last_shot_speed']
    player_2_shot_speed = row['player_2_last_shot_speed']
    player_1_speed = row['player_1_last_player_speed']
    player_2_speed = row['player_2_last_player_speed']

    avg_player_1_shot_speed = row['player_1_average_shot_speed']
    avg_player_2_shot_speed = row['player_2_average_shot_speed']
    avg_player_1_speed = row['player_1_average_player_speed']
    avg_player_2_speed = row['player_2_average_player_speed']

    width = 370
    height = 230

    start_x = frame.shape[1] - 410
    start_y = frame.shape[0] - 500
    end_x = start_x + width
    end_y = start_y + height

    overlay = frame.copy()
    cv2.rectangle(overlay, (start_x, start_y), (end_x, end_y), (0, 0, 0), -1)
    alpha = 0.5
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)

    cv2.putText(frame, "      Player 1     Player 2", (start_x + 90, start_y + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)

    cv2.putText(frame, "Est. Shot Spd", (start_x + 10, start_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"{player_1_shot_speed:.1f} km/h    {player_2_shot_speed:.1f} km/h", (start_x + 135, start_y + 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "Est. Plr Spd", (start_x + 10, start_y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"{player_1_speed:.1f} km/h    {player_2_speed:.1f} km/h", (start_x + 135, start_y + 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "Est. Avg Shot", (start_x + 10, start_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"{avg_player_1_shot_speed:.1f} km/h    {avg_player_2_shot_speed:.1f} km/h", (start_x + 135, start_y + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    cv2.putText(frame, "Est. Avg Plr", (start_x + 10, start_y + 200), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.putText(frame, f"{avg_player_1_speed:.1f} km/h    {avg_player_2_speed:.1f} km/h", (start_x + 135, start_y + 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    return frame


def draw_player_stats(output_video_frames, player_stats):
    for index, row in player_stats.iterrows():
        output_video_frames[index] = draw_frame_player_stats(output_video_frames[index], row)
    return output_video_frames
