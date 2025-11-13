import cv2
import mediapipe as mp

# Initialize mediapipe modules
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose

# Start webcam (0 = default camera)
cap = cv2.VideoCapture(0)

# Check if camera opened successfully
if not cap.isOpened():
    print("❗ Could not open webcam. Trying another index...")
    cap = cv2.VideoCapture(1)

if not cap.isOpened():
    raise Exception("❗ No webcam found. Make sure camera is connected and not used by another app.")

print("✔ Webcam connected. Press 'Q' to quit.\n")

# Mediapipe Pose instance
with mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as pose:

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❗ Failed to read from webcam.")
            break

        # Convert BGR → RGB for Mediapipe
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(img_rgb)

        # Convert back to BGR for OpenCV display
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Draw pose landmarks & connections
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                img_bgr,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=3, circle_radius=3),  # Red points
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3)  # Green lines
            )

        # Display output
        cv2.imshow("Mediapipe Pose Detection", img_bgr)

        # Quit on pressing Q
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("✔ Webcam closed.")
