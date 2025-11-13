import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ---------------------------
# Angle Function
# ---------------------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# ---------------------------
# Webcam
# ---------------------------
cap = cv2.VideoCapture(0)
print("✔ Posture Detection Started — Press 'Q' to Quit.\n")

with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while True:

        ret, frame = cap.read()
        if not ret:
            print("Camera error!")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            landmarks = results.pose_landmarks.landmark

            # IMPORTANT BODY POINTS
            shoulder = [landmarks[11].x * w, landmarks[11].y * h]
            hip      = [landmarks[23].x * w, landmarks[23].y * h]
            knee     = [landmarks[25].x * w, landmarks[25].y * h]
            ear      = [landmarks[7].x * w, landmarks[7].y * h]

            # ---------------------------
            # BACK/POSTURE ANGLE
            # ---------------------------
            back_angle = calculate_angle(shoulder, hip, knee)

            # ---------------------------
            # NECK POSTURE CHECK
            # ---------------------------
            neck_angle = calculate_angle(ear, shoulder, hip)

            # ---------------------------
            # DETECTION LOGIC
            # ---------------------------
            posture_ok = True
            messages = []

            # Back should be >= 150° (near straight)
            if back_angle < 150:
                posture_ok = False
                messages.append("Back Bent!")

            # Neck forward head posture > 50°
            if neck_angle > 50:
                posture_ok = False
                messages.append("Neck Forward!")

            # ---------------------------
            # DISPLAY ON SCREEN
            # ---------------------------
            if posture_ok:
                cv2.putText(frame, "✔ Good Posture",
                            (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 255, 0), 3)
            else:
                cv2.putText(frame, "⚠ Bad Posture",
                            (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1.2, (0, 0, 255), 3)

                # List warnings
                y_offset = 90
                for msg in messages:
                    cv2.putText(frame, msg,
                                (10, y_offset),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1, (0, 255, 255), 2)
                    y_offset += 35

            # Show angles for debugging
            cv2.putText(frame, f"Back Angle: {int(back_angle)}",
                        (10, h - 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 0), 2)

            cv2.putText(frame, f"Neck Angle: {int(neck_angle)}",
                        (10, h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 0), 2)

        cv2.imshow("Posture Detection", frame)

        # Quit on Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
