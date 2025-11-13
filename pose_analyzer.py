from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np


def calculate_angle(a, b, c):
    """Return the angle (in degrees) for the joint defined by points a-b-c."""
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


class PoseAnalyzer:
    """Encapsulates pose tracking, reps counting, and posture estimation."""

    def __init__(self):
        self._mp_pose = mp.solutions.pose
        self._mp_drawing = mp.solutions.drawing_utils
        self._pose = self._mp_pose.Pose(
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        self.reset()

    def reset(self):
        """Reset counters and stages."""
        self.curl_count = 0
        self.curl_stage = None

        self.squat_count = 0
        self.squat_stage = None

        self.pushup_count = 0
        self.pushup_stage = None

        self.posture_status = "OK"
        self.start_time = datetime.now()

    def process(self, frame, mode="all"):
        """Annotate frame with pose landmarks, counters, and posture status."""
        frame = cv2.flip(frame, 1)
        height, width, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self._pose.process(rgb)

        if results.pose_landmarks:
            self._mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self._mp_pose.POSE_CONNECTIONS
            )

            lm = results.pose_landmarks.landmark

            shoulder = [lm[11].x * width, lm[11].y * height]
            elbow = [lm[13].x * width, lm[13].y * height]
            wrist = [lm[15].x * width, lm[15].y * height]

            hip = [lm[23].x * width, lm[23].y * height]
            knee = [lm[25].x * width, lm[25].y * height]
            ankle = [lm[27].x * width, lm[27].y * height]

            ear = [lm[7].x * width, lm[7].y * height]

            # Curl counter
            elbow_angle = calculate_angle(shoulder, elbow, wrist)
            if mode in ("all", "curls"):
                if elbow_angle > 150:
                    self.curl_stage = "down"
                if elbow_angle < 40 and self.curl_stage == "down":
                    self.curl_stage = "up"
                    self.curl_count += 1

            # Squat counter
            if mode in ("all", "squats"):
                knee_angle = calculate_angle(hip, knee, ankle)
                if knee_angle > 160:
                    self.squat_stage = "up"
                if knee_angle < 90 and self.squat_stage == "up":
                    self.squat_stage = "down"
                    self.squat_count += 1

            # Push-up counter (re-using elbow angle)
            if mode in ("all", "pushups"):
                push_angle = elbow_angle
                if push_angle > 160:
                    self.pushup_stage = "up"
                if push_angle < 80 and self.pushup_stage == "up":
                    self.pushup_stage = "down"
                    self.pushup_count += 1

            # Posture detection
            back_angle = calculate_angle(shoulder, hip, knee)
            neck_angle = calculate_angle(ear, shoulder, hip)

            if back_angle < 150:
                self.posture_status = "BAD BACK"
            elif neck_angle > 50:
                self.posture_status = "NECK FORWARD"
            else:
                self.posture_status = "OK"

        self._overlay_metrics(frame, mode)
        return frame

    def _overlay_metrics(self, frame, mode):
        """Overlay the computed metrics on the frame."""
        cv2.rectangle(frame, (0, 0), (420, 260), (25, 25, 45), -1)

        now = datetime.now()
        current_time = now.strftime("%I:%M:%S %p")
        elapsed = now - self.start_time if self.start_time else now - now
        minutes, seconds = divmod(int(elapsed.total_seconds()), 60)
        stopwatch = f"{minutes:02d}:{seconds:02d}"

        cv2.putText(
            frame, f"Time: {current_time}", (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (152, 245, 255), 2
        )
        cv2.putText(
            frame, f"Elapsed: {stopwatch}", (220, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 215, 0), 2
        )

        y = 65

        if mode in ("all", "curls"):
            cv2.putText(
                frame, f"Curls: {self.curl_count}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 215, 0), 3
            )
            y += 50

        if mode in ("all", "squats"):
            cv2.putText(
                frame, f"Squats: {self.squat_count}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (144, 238, 144), 3
            )
            y += 50

        if mode in ("all", "pushups"):
            cv2.putText(
                frame, f"Push-Ups: {self.pushup_count}", (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 160, 122), 3
            )
            y += 50

        hints = self._current_hints(mode)
        for hint in hints:
            cv2.putText(
                frame, hint, (15, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
            y += 35

    def _current_hints(self, mode):
        """Return contextual coaching cues based on detected stages/posture."""
        hints = []

        if mode == "curls":
            if self.curl_stage == "down":
                hints.append("Curl: Stretch arms fully before curling up.")
            elif self.curl_stage == "up":
                hints.append("Curl: Squeeze biceps and control the drop.")

        if mode == "squats":
            if self.squat_stage == "up":
                hints.append("Squat: Push hips back and lower slowly.")
            elif self.squat_stage == "down":
                hints.append("Squat: Drive through heels to stand tall.")

        if mode == "pushups":
            if self.pushup_stage == "up":
                hints.append("Push-Up: Lower chest keeping back straight.")
            elif self.pushup_stage == "down":
                hints.append("Push-Up: Extend arms without letting hips sag.")

        return hints

    def close(self):
        """Release Pose resources."""
        if self._pose:
            self._pose.close()
            self._pose = None

    def __del__(self):
        self.close()


