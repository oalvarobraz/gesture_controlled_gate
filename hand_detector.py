import os
import math
import time
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = "hand_landmarker.task"

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

class HandDetector:
    """
    Hand detection module utilizing MediaPipe HandLandmarker in VIDEO running mode
    with temporal Exponential Moving Average (EMA) landmark smoothing.
    """
    def __init__(self, model_path=MODEL_PATH, min_confidence=0.4, smoothing_factor=0.6):
        self.model_path = model_path
        self.min_confidence = min_confidence
        self.smoothing_factor = smoothing_factor
        self.prev_landmarks = None
        self.start_time = time.time()
        
        self._ensure_model_exists()
        
        base_options = python.BaseOptions(model_asset_path=self.model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=self.min_confidence,
            min_hand_presence_confidence=self.min_confidence,
            min_tracking_confidence=self.min_confidence
        )
        self.landmarker = vision.HandLandmarker.create_from_options(options)

    def _ensure_model_exists(self):
        """Downloads the HandLandmarker task asset if missing locally."""
        if not os.path.exists(self.model_path):
            print(f"[HandDetector] Downloading HandLandmarker model asset ({self.model_path})...")
            try:
                urllib.request.urlretrieve(MODEL_URL, self.model_path)
                print("[HandDetector] Model asset downloaded successfully.")
            except Exception as e:
                print(f"[HandDetector ERROR] Failed to download model asset: {e}")
                raise

    def process_frame(self, frame, auto_contrast=False):
        """
        Processes an input frame using continuous temporal video detection.
        """
        h, w, _ = frame.shape
        
        processed_frame = frame
        if auto_contrast:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if gray.mean() < 90:
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
                limg = cv2.merge((clahe.apply(l), a, b))
                processed_frame = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)

        rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        timestamp_ms = int((time.time() - self.start_time) * 1000)
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        
        gesture_name = "NONE"
        gate_state = None
        finger_count = 0
        finger_states = [False, False, False, False, False]
        bbox = None

        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            landmarks = result.hand_landmarks[0]
            
            curr_pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
            if self.prev_landmarks is None or len(self.prev_landmarks) != len(curr_pts):
                smoothed_pts = curr_pts
            else:
                smoothed_pts = self.smoothing_factor * curr_pts + (1 - self.smoothing_factor) * self.prev_landmarks
            self.prev_landmarks = smoothed_pts

            px_coords = [(int(pt[0] * w), int(pt[1] * h)) for pt in smoothed_pts]
            x_min = max(0, min(p[0] for p in px_coords) - 20)
            y_min = max(0, min(p[1] for p in px_coords) - 20)
            x_max = min(w, max(p[0] for p in px_coords) + 20)
            y_max = min(h, max(p[1] for p in px_coords) + 20)
            bbox = (x_min, y_min, x_max, y_max)

            finger_count, finger_states = self._analyze_finger_positions(smoothed_pts)

            if finger_count >= 3:
                gesture_name = "OPEN_HAND"
                gate_state = 1
            elif finger_count <= 1:
                gesture_name = "CLOSED_HAND"
                gate_state = 0
            else:
                gesture_name = "PARTIAL"
                gate_state = 1 if finger_count >= 2 else 0
        else:
            self.prev_landmarks = None

        return gesture_name, gate_state, finger_count, finger_states, result, bbox

    def _analyze_finger_positions(self, pts):
        """
        Calculates rotation-invariant finger extension using landmark distance ratios.
        """
        def dist(p1, p2):
            return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

        wrist = pts[0]
        thumb_tip = pts[4]
        thumb_mcp = pts[2]
        pinky_mcp = pts[17]

        finger_states = []

        d_thumb_pinky = dist(thumb_tip, pinky_mcp)
        d_mcp_pinky = dist(thumb_mcp, pinky_mcp)
        d_thumb_wrist = dist(thumb_tip, wrist)
        d_mcp_wrist = dist(thumb_mcp, wrist)
        
        thumb_open = (d_thumb_pinky / (d_mcp_pinky + 1e-6) > 1.12) or (d_thumb_wrist > d_mcp_wrist * 1.15)
        finger_states.append(thumb_open)

        fingers_config = [
            (5, 6, 8),
            (9, 10, 12),
            (13, 14, 16),
            (17, 18, 20)
        ]

        for mcp_i, pip_i, tip_i in fingers_config:
            mcp = pts[mcp_i]
            pip = pts[pip_i]
            tip = pts[tip_i]

            d_tip_mcp = dist(tip, mcp)
            d_pip_mcp = dist(pip, mcp)
            d_tip_wrist = dist(tip, wrist)
            d_pip_wrist = dist(pip, wrist)

            is_open = (d_tip_mcp / (d_pip_mcp + 1e-6) > 1.25) and (d_tip_wrist > d_pip_wrist * 1.05)
            finger_states.append(is_open)

        return sum(finger_states), finger_states

    def draw_landmarks(self, frame, result, gate_state, gesture_name, finger_count, finger_states, bbox):
        """
        Draws visual HUD overlay and hand landmark overlays on frame.
        """
        h, w, _ = frame.shape

        if self.prev_landmarks is not None:
            pts = [(int(p[0] * w), int(p[1] * h)) for p in self.prev_landmarks]
            
            for s_idx, e_idx in HAND_CONNECTIONS:
                cv2.line(frame, pts[s_idx], pts[e_idx], (255, 180, 0), 2, cv2.LINE_AA)

            tip_indices = [4, 8, 12, 16, 20]
            for idx, pt in enumerate(pts):
                if idx in tip_indices:
                    f_idx = tip_indices.index(idx)
                    is_open = finger_states[f_idx] if f_idx < len(finger_states) else False
                    
                    main_color = (0, 255, 100) if is_open else (0, 50, 255)
                    glow_color = (0, 255, 200) if is_open else (100, 100, 255)
                    
                    cv2.circle(frame, pt, 12, glow_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, pt, 8, main_color, -1, cv2.LINE_AA)
                    cv2.circle(frame, pt, 3, (255, 255, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(frame, pt, 4, (0, 255, 255), -1, cv2.LINE_AA)

            if bbox:
                x1, y1, x2, y2 = bbox
                box_color = (0, 255, 100) if gate_state == 1 else (0, 80, 255)
                
                l = 25
                t = 3
                cv2.line(frame, (x1, y1), (x1 + l, y1), box_color, t)
                cv2.line(frame, (x1, y1), (x1, y1 + l), box_color, t)
                cv2.line(frame, (x2, y1), (x2 - l, y1), box_color, t)
                cv2.line(frame, (x2, y1), (x2, y1 + l), box_color, t)
                cv2.line(frame, (x1, y2), (x1 + l, y2), box_color, t)
                cv2.line(frame, (x1, y2), (x1, y2 - l), box_color, t)
                cv2.line(frame, (x2, y2), (x2 - l, y2), box_color, t)
                cv2.line(frame, (x2, y2), (x2, y2 - l), box_color, t)

                label_text = f"HAND: {gesture_name} ({finger_count}/5)"
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + 220, y1), box_color, -1)
                cv2.putText(frame, label_text, (x1 + 8, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 2, cv2.LINE_AA)

        overlay = frame.copy()
        cv2.rectangle(overlay, (15, 15), (540, 140), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (15, 15), (540, 140), (80, 80, 100), 1, cv2.LINE_AA)

        if gate_state == 1:
            status_title = "GATE OPEN (0 deg)"
            status_color = (0, 255, 100)
            signal_code = "SERIAL COMMAND: '1'"
        elif gate_state == 0:
            status_title = "GATE CLOSED (130 deg)"
            status_color = (0, 70, 255)
            signal_code = "SERIAL COMMAND: '0'"
        else:
            status_title = "TRACKER ACTIVE (Searching...)"
            status_color = (0, 220, 255)
            signal_code = "SERIAL COMMAND: NONE"

        cv2.putText(frame, "GESTURE CONTROLLED GATE SYSTEM", (30, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame, status_title, (30, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.75, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, signal_code, (30, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)

        dx = 30
        finger_labels = ["Thb", "Idx", "Mid", "Rng", "Pky"]
        for i, fname in enumerate(finger_labels):
            is_on = finger_states[i] if (self.prev_landmarks is not None and i < len(finger_states)) else False
            p_color = (0, 255, 100) if is_on else (0, 0, 200)
            
            cv2.rectangle(frame, (dx, 106), (dx + 85, 130), (30, 30, 40), -1)
            cv2.rectangle(frame, (dx, 106), (dx + 85, 130), p_color, 1)
            cv2.circle(frame, (dx + 12, 118), 4, p_color, -1)
            cv2.putText(frame, f"{fname}: {'ON' if is_on else 'OFF'}", (dx + 22, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
            dx += 95

        gate_cx, gate_cy = 485, 75
        if gate_state == 1:
            cv2.line(frame, (gate_cx, gate_cy), (gate_cx, gate_cy - 42), (0, 255, 100), 5, cv2.LINE_AA)
            cv2.circle(frame, (gate_cx, gate_cy), 8, (255, 255, 255), -1, cv2.LINE_AA)
        elif gate_state == 0:
            cv2.line(frame, (gate_cx, gate_cy), (gate_cx + 42, gate_cy), (0, 70, 255), 5, cv2.LINE_AA)
            cv2.circle(frame, (gate_cx, gate_cy), 8, (255, 255, 255), -1, cv2.LINE_AA)

        return frame

    def close(self):
        """Releases MediaPipe landmarker resources."""
        if hasattr(self, 'landmarker') and self.landmarker:
            try:
                self.landmarker.close()
            except Exception:
                pass
