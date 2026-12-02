import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# ============================================================
# PATHS
# ============================================================

MODEL_PATH = "asl_model.keras"
HAND_MODEL_PATH = "hand_landmarker.task"
CLASSES_PATH = "asl_classes.txt"

# ============================================================
# LOAD MODEL
# ============================================================

print("Loading ASL model...")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASSES_PATH, "r") as f:
    classes = [line.strip() for line in f.readlines()]

print("Model loaded.")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Classes:", classes)

# ============================================================
# MEDIAPIPE HAND LANDMARKER
# ============================================================

print("Loading MediaPipe...")

BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)

print("MediaPipe loaded.")

# ============================================================
# CAMERA
# ============================================================

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("ERROR: Camera open nahi hua.")
    exit()

cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("Camera ready.")
print("Hand ko camera ke saamne rakho.")
print("Q = Quit")

# ============================================================
# SETTINGS
# ============================================================

CONFIDENCE_THRESHOLD = 0.70

# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cam.read()

    if not ret:
        print("Camera frame read nahi hua.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    # ========================================================
    # MEDIAPIPE IMAGE
    # ========================================================

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # ========================================================
    # HAND DETECTION
    # ========================================================

    result = landmarker.detect(mp_image)

    predicted_text = "No Hand"
    confidence = 0.0

    # ========================================================
    # IF HAND DETECTED
    # ========================================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]

        # ----------------------------------------------------
        # FIND HAND BOUNDING BOX
        # ----------------------------------------------------

        x_coordinates = [
            int(lm.x * w)
            for lm in landmarks
        ]

        y_coordinates = [
            int(lm.y * h)
            for lm in landmarks
        ]

        x1 = max(0, min(x_coordinates) - 40)
        y1 = max(0, min(y_coordinates) - 40)

        x2 = min(w, max(x_coordinates) + 40)
        y2 = min(h, max(y_coordinates) + 40)

        # ----------------------------------------------------
        # CROP HAND
        # ----------------------------------------------------

        hand = frame[y1:y2, x1:x2]

        if hand.size > 0:

            # =================================================
            # GRAYSCALE
            # =================================================

            gray = cv2.cvtColor(
                hand,
                cv2.COLOR_BGR2GRAY
            )

            # =================================================
            # MAKE SQUARE
            # =================================================

            hh, ww = gray.shape

            size = max(hh, ww)

            square = np.zeros(
                (size, size),
                dtype=np.uint8
            )

            y_offset = (size - hh) // 2
            x_offset = (size - ww) // 2

            square[
                y_offset:y_offset + hh,
                x_offset:x_offset + ww
            ] = gray

            # =================================================
            # RESIZE
            # =================================================

            img = cv2.resize(
                square,
                (64, 64)
            )

            # =================================================
            # NORMALIZE
            # =================================================

            img = img.astype(
                np.float32
            ) / 255.0

            # =================================================
            # MODEL INPUT
            # =================================================

            img = img.reshape(
                1,
                64,
                64,
                1
            )

            # =================================================
            # PREDICTION
            # =================================================

            prediction = model.predict(
                img,
                verbose=0
            )[0]

            class_index = int(
                np.argmax(prediction)
            )

            confidence = float(
                prediction[class_index]
            )

            # =================================================
            # CONFIDENCE CHECK
            # =================================================

            if confidence >= CONFIDENCE_THRESHOLD:

                predicted_text = classes[class_index]

            else:

                predicted_text = "Unknown"

        # ====================================================
        # DRAW HAND BOX
        # ====================================================

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # ====================================================
        # DRAW LANDMARKS
        # ====================================================

        for landmark in landmarks:

            px = int(
                landmark.x * w
            )

            py = int(
                landmark.y * h
            )

            cv2.circle(
                frame,
                (px, py),
                3,
                (0, 255, 255),
                -1
            )

        # ====================================================
        # HAND DETECTED TEXT
        # ====================================================

        cv2.putText(
            frame,
            "HAND DETECTED",
            (x1, max(30, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ========================================================
    # DISPLAY PREDICTION
    # ========================================================

    cv2.putText(
        frame,
        "Predicted: " + predicted_text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Confidence: {:.2f}".format(confidence),
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "Q = Quit",
        (20, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "ASL Sign Language Recognition",
        frame
    )

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

# ============================================================
# CLEANUP
# ============================================================

cam.release()
landmarker.close()
cv2.destroyAllWindows()

print("Program closed.")