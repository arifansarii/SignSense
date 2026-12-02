import cv2
import numpy as np
import mediapipe as mp

MODEL_PATH = "hand_landmarker.task"

# MediaPipe Tasks
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1
)

landmarker = HandLandmarker.create_from_options(options)

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Camera open nahi hua.")
    exit()

print("Camera ready.")
print("Green box ke andar hand rakho.")
print("Q = Quit")

x, y, w, h = 300, 100, 300, 300

while True:

    ret, frame = cam.read()

    if not ret:
        print("Camera frame nahi mila.")
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, 480))

    # MediaPipe RGB image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    # Detect hand
    result = landmarker.detect(mp_image)

    detected = False

    if result.hand_landmarks:

        detected = True

        # First hand landmarks
        landmarks = result.hand_landmarks[0]

        # Find bounding box
        xs = [int(lm.x * frame.shape[1]) for lm in landmarks]
        ys = [int(lm.y * frame.shape[0]) for lm in landmarks]

        x1 = max(0, min(xs) - 20)
        y1 = max(0, min(ys) - 20)
        x2 = min(frame.shape[1], max(xs) + 20)
        y2 = min(frame.shape[0], max(ys) + 20)

        # Draw hand box
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

    # Main ROI
    cv2.rectangle(
        frame,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    if detected:
        text = "HAND DETECTED"
    else:
        text = "NO HAND"

    cv2.putText(
        frame,
        text,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.imshow("MediaPipe Hand Detection", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cam.release()
landmarker.close()
cv2.destroyAllWindows()