import cv2
import numpy as np
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    if angle > 180: angle = 360 - angle
    return angle

count = 0
stage = None

cap = cv2.VideoCapture(0)
print("🤸 Pushups + Posture Mode — Press 'Q' to Quit\n")

with mp_pose.Pose(min_detection_confidence=0.5,
                  min_tracking_confidence=0.5) as pose:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)

        posture_status = "OK"

        if results.pose_landmarks:
            mp_drawing.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            lm = results.pose_landmarks.landmark

            shoulder = [lm[11].x*w, lm[11].y*h]
            elbow    = [lm[13].x*w, lm[13].y*h]
            wrist    = [lm[15].x*w, lm[15].y*h]

            hip      = [lm[23].x*w, lm[23].y*h]
            knee     = [lm[25].x*w, lm[25].y*h]
            ear      = [lm[7].x*w, lm[7].y*h]

            push_angle = calculate_angle(shoulder, elbow, wrist)
            back_angle = calculate_angle(shoulder, hip, knee)
            neck_angle = calculate_angle(ear, shoulder, hip)

            if push_angle > 160:
                stage = "up"
            if push_angle < 80 and stage == "up":
                stage = "down"
                count += 1

            if back_angle < 150:
                posture_status = "BAD BACK"
            elif neck_angle > 50:
                posture_status = "NECK FORWARD"

        # UI
        cv2.rectangle(frame, (0,0), (300,140), (0,0,0), -1)

        cv2.putText(frame, f"Pushups: {count}", (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0,255,0), 3)

        color = (0,255,0) if posture_status=="OK" else (0,0,255)
        cv2.putText(frame, f"Posture: {posture_status}", (10,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, color, 3)

        cv2.imshow("Pushup Counter + Posture", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()
