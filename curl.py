import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ---------------------------
# Angle Calculation Function
# ---------------------------
def calculate_angle(a, b, c):
    a = np.array(a)  # First point
    b = np.array(b)  # Middle (joint)
    c = np.array(c)  # Last

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctatan2(a[1] - b[1], a[0] - b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle

# ---------------------------
# Curl Count Variables
# ---------------------------
count = 0
stage = None  # "up" or "down"

# ---------------------------
# Webcam
# ---------------------------
cap = cv2.VideoCapture(0)

print("✔ Curl Counter Ready! Press 'Q' to Quit.\n")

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

        # Convert to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            landmarks = results.pose_landmarks.landmark

            # LEFT ARM POINTS
            shoulder = [landmarks[11].x * w, landmarks[11].y * h]
            elbow    = [landmarks[13].x * w, landmarks[13].y * h]
            wrist    = [landmarks[15].x * w, landmarks[15].y * h]

            # Compute angle
            angle = calculate_angle(shoulder, elbow, wrist)

            # Display angle
            cv2.putText(frame, str(int(angle)),
                        (int(elbow[0]), int(elbow[1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            # ---------------------------
            # Curl Counter Logic
            # ---------------------------
            if angle > 150:       # Arm straight
                stage = "down"
            if angle < 45 and stage == "down":  # Arm fully bent
                stage = "up"
                count += 1

            # SHOW COUNT
            cv2.putText(frame, f"Curls: {count}",
                        (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        # Show window
        cv2.imshow("Curl Counter", frame)

        # Quit on Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
