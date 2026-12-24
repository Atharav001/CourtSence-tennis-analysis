import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from torchvision import models


class CourtLineDetector:
    def __init__(self, model_path):
        self.model = models.resnet50(weights=None)
        self.model.fc = torch.nn.Linear(self.model.fc.in_features, 14 * 2)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_tensor = self.transform(image_rgb).unsqueeze(0)
        with torch.no_grad():
            outputs = self.model(image_tensor)
        keypoints = outputs.squeeze().cpu().numpy()
        original_h, original_w = image.shape[:2]
        keypoints[::2] *= original_w / 224.0
        keypoints[1::2] *= original_h / 224.0

        return keypoints

    @staticmethod
    def _frame_signature(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (64, 36)).astype(np.float32)

    def predict_with_cut_detection(self, frame_iter, cut_threshold=25.0, drift_threshold=35.0):
        """
        Scan a frame iterator, calibrate court keypoints on frame 0, and flag/recalibrate
        whenever a camera cut or large camera drift is detected.
        Returns (segments, cut_frames, drift_frames) where segments is a list of
        (start_frame, keypoints) tuples.
        """
        segments = []
        cut_frames = []
        drift_frames = []
        prev_sig = None
        anchor_sig = None

        for frame_idx, frame in frame_iter:
            sig = self._frame_signature(frame)
            if frame_idx == 0:
                segments.append((0, self.predict(frame)))
                prev_sig = sig
                anchor_sig = sig
                continue

            step_diff = float(np.mean(np.abs(sig - prev_sig)))
            drift_diff = float(np.mean(np.abs(sig - anchor_sig)))

            if step_diff >= cut_threshold:
                cut_frames.append(frame_idx)
                segments.append((frame_idx, self.predict(frame)))
                anchor_sig = sig
            elif drift_diff >= drift_threshold:
                drift_frames.append(frame_idx)
                segments.append((frame_idx, self.predict(frame)))
                anchor_sig = sig

            prev_sig = sig

        return segments, cut_frames, drift_frames

    def draw_keypoints(self, image, keypoints):
        # Plot keypoints on the image
        for i in range(0, len(keypoints), 2):
            x = int(keypoints[i])
            y = int(keypoints[i + 1])
            cv2.putText(image, str(i // 2), (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)
        return image

    def draw_keypoints_on_video(self, video_frames, keypoints):
        output_video_frames = []
        for frame in video_frames:
            frame = self.draw_keypoints(frame, keypoints)
            output_video_frames.append(frame)
        return output_video_frames
