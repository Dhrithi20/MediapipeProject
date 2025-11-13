import cv2
import mediapipe as mp
import numpy as np

# ------------------------------------------------
# SETUP
# ------------------------------------------------
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose


# -----------------------------------------------
# ANGLE CALCULATION
# -----------------------------------------------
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


# ------------------------------------------------
# FITNESS COUNTERS
# ------------------------------------------------
curl_count = 0
curl_stage = None

squat_count = 0
squat_stage = None

pushup_count = 0
pushup_stage = None

# ------------------------------------------------
# POSTURE FLAGS
# ------------------------------------------------
posture_status = "OK"


# ------------------------------------------------
# START CAMERA
# ------------------------------------------------
cap = cv2.VideoCapture(0)
print("\n🔥 All-in-One Fitness App Started — Press 'Q' to Quit.\n")

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:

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

            lm = results.pose_landmarks.landmark

            # IMPORTANT LANDMARKS
            shoulder = [lm[11].x * w, lm[11].y * h]
            elbow    = [lm[13].x * w, lm[13].y * h]
            wrist    = [lm[15].x * w, lm[15].y * h]

            hip      = [lm[23].x * w, lm[23].y * h]
            knee     = [lm[25].x * w, lm[25].y * h]
            ankle    = [lm[27].x * w, lm[27].y * h]

            ear      = [lm[7].x * w, lm[7].y * h]

            # ------------------------------------------------
            # 1️⃣ CURL COUNTER
            # ------------------------------------------------
            elbow_angle = calculate_angle(shoulder, elbow, wrist)

            if elbow_angle > 150:
                curl_stage = "down"
            if elbow_angle < 40 and curl_stage == "down":
                curl_stage = "up"
                curl_count += 1

            # ------------------------------------------------
            # 2️⃣ SQUAT COUNTER
            # ------------------------------------------------
            knee_angle = calculate_angle(hip, knee, ankle)

            if knee_angle > 160:
                squat_stage = "up"
            if knee_angle < 90 and squat_stage == "up":
                squat_stage = "down"
                squat_count += 1

            # ------------------------------------------------
            # 3️⃣ PUSH-UP COUNTER
            # ------------------------------------------------
            push_angle = elbow_angle  # same elbow angle works for pushups

            if push_angle > 160:
                pushup_stage = "up"
            if push_angle < 80 and pushup_stage == "up":
                pushup_stage = "down"
                pushup_count += 1

            # ------------------------------------------------
            # 4️⃣ POSTURE DETECTION
            # ------------------------------------------------
            back_angle = calculate_angle(shoulder, hip, knee)
            neck_angle = calculate_angle(ear, shoulder, hip)

            if back_angle < 150:
                posture_status = "BAD BACK"
            elif neck_angle > 50:
                posture_status = "NECK FORWARD"
            else:
                posture_status = "OK"

        # ------------------------------------------------
        # DISPLAY INFO
        # ------------------------------------------------

        # Background panel
        cv2.rectangle(frame, (0, 0), (300, 230), (0, 0, 0), -1)

        # Exercise counters
        cv2.putText(frame, f"Curls: {curl_count}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 3)

        cv2.putText(frame, f"Squats: {squat_count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 3)

        cv2.putText(frame, f"Push-Ups: {pushup_count}", (10, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

        # Posture status
        color = (0, 255, 0) if posture_status == "OK" else (0, 0, 255)
        cv2.putText(frame, f"Posture: {posture_status}",
                    (10, 190),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,
                    color, 3)

        # ------------------------------------------------
        # SHOW FRAME
        # ------------------------------------------------
        cv2.imshow("All-in-One Fitness App", frame)

        # Quit on Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


cap.release()
cv2.destroyAllWindows()
print("\n✔ Session Ended.\n")
