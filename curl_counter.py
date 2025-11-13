import cv2
import numpy as np
import mediapipe as mp

# Mediapipe setup
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# ------------------------------------
# ANGLE CALCULATION
# ------------------------------------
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


# ------------------------------------
# CURL COUNTER VARIABLES
# ------------------------------------
count = 0
stage = None
score = 0
correction = "Ready"


# ------------------------------------
# START CAMERA
# ------------------------------------
cap = cv2.VideoCapture(0)
print("💪 Curl Counter With Score + Correction — Press 'Q' to Quit\n")

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:

    while True:

        ret, frame = cap.read()
        if not ret:
            print("Camera error!")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        # Convert to RGB for Mediapipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        # ------------------------------------
        # DETECT + COUNT CURLS
        # ------------------------------------
        if results.pose_landmarks:

            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            lm = results.pose_landmarks.landmark

            shoulder = [lm[11].x * w, lm[11].y * h]
            elbow    = [lm[13].x * w, lm[13].y * h]
            wrist    = [lm[15].x * w, lm[15].y * h]

            angle = calculate_angle(shoulder, elbow, wrist)

            # Show angle text
            cv2.putText(frame, f"{int(angle)}°",
                        (int(elbow[0]) - 20, int(elbow[1]) - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

            # Correction logic
            if angle > 160:
                correction = "Extend your arm"
                stage = "down"

            elif angle < 30:
                correction = "Curl complete"
                if stage == "down":
                    stage = "up"
                    count += 1
                    score += 10  # +10 score per curl
                    correction = "Good rep!"

            else:
                correction = "Curl properly"

        # ------------------------------------
        # DISPLAY PANEL
        # ------------------------------------
        cv2.rectangle(frame, (0, 0), (350, 160), (0, 0, 0), -1)

        # Count
        cv2.putText(frame, f"Curls: {count}",
                    (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, (0, 255, 0), 3)

        # Score
        cv2.putText(frame, f"Score: {score}",
                    (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, (255, 255, 0), 3)

        # Correction message
        cv2.putText(frame, f"{correction}",
                    (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (255, 0, 0), 3)

        # Show output frame
        cv2.imshow("Curl Counter", frame)

        # Quit on Q key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
