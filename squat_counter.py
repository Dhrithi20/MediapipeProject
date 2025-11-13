import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# -------------------------------
# ANGLE CALCULATION FUNCTION
# -------------------------------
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


# -------------------------------
# SQUAT COUNTER VARIABLES
# -------------------------------
count = 0
stage = None   # "up" or "down"


# -------------------------------
# START CAMERA
# -------------------------------
cap = cv2.VideoCapture(0)
print("🦵 Squat Counter Started — Press 'Q' to Quit\n")

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:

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

        # ----------------------------------------
        # SQUAT LOGIC
        # ----------------------------------------
        if results.pose_landmarks:

            mp_drawing.draw_landmarks(
                frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            lm = results.pose_landmarks.landmark

            # Left leg keypoints
            hip   = [lm[23].x * w, lm[23].y * h]
            knee  = [lm[25].x * w, lm[25].y * h]
            ankle = [lm[27].x * w, lm[27].y * h]

            # Knee angle
            angle = calculate_angle(hip, knee, ankle)

            # Show angle
            cv2.putText(frame, str(int(angle)),
                        (int(knee[0]) - 20, int(knee[1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 255), 2)

            # Count logic
            if angle > 160:
                stage = "up"
            if angle < 90 and stage == "up":
                stage = "down"
                count += 1

        # ----------------------------------------
        # DISPLAY PANEL
        # ----------------------------------------
        cv2.rectangle(frame, (0, 0), (250, 80), (0, 0, 0), -1)

        cv2.putText(frame, f"Squats: {count}",
                    (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5, (0, 255, 0), 3)

        cv2.imshow("Squat Counter", frame)

        # Quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()
