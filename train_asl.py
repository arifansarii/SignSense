import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "asl_model.keras"
CLASS_PATH = "asl_classes.txt"
HAND_MODEL_PATH = "hand_landmarker.task"

IMG_SIZE = 64


# ============================================================
# LOAD TRAINED MODEL
# ============================================================

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)


# ============================================================
# LOAD CLASS NAMES
# ============================================================

with open(CLASS_PATH, "r") as f:
    classes = [line.strip() for line in f if line.strip()]

print("Classes:", classes)
print("Number of classes:", len(classes))


# ============================================================
# MEDIA PIPE HAND LANDMARKER
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=HAND_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

detector = vision.HandLandmarker.create_from_options(
    options
)


# ============================================================
# OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Webcam open nahi ho raha.")
    exit()

print("Webcam started.")
print("Press Q to quit.")


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    # --------------------------------------------------------
    # READ FRAME
    # --------------------------------------------------------

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Frame read nahi hua.")
        break

    # Mirror webcam
    frame = cv2.flip(frame, 1)

    height, width, _ = frame.shape


    # --------------------------------------------------------
    # CONVERT BGR → RGB FOR MEDIAPIPE
    # --------------------------------------------------------

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )


    # --------------------------------------------------------
    # DETECT HAND
    # --------------------------------------------------------

    result = detector.detect(mp_image)


    # ========================================================
    # HAND FOUND
    # ========================================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]


        # ----------------------------------------------------
        # GET BOUNDING BOX
        # ----------------------------------------------------

        x_coordinates = [
            landmark.x for landmark in landmarks
        ]

        y_coordinates = [
            landmark.y for landmark in landmarks
        ]

        x_min = int(min(x_coordinates) * width)
        x_max = int(max(x_coordinates) * width)

        y_min = int(min(y_coordinates) * height)
        y_max = int(max(y_coordinates) * height)


        # ----------------------------------------------------
        # ADD PADDING
        # ----------------------------------------------------

        padding = 30

        x_min = max(0, x_min - padding)
        y_min = max(0, y_min - padding)

        x_max = min(width, x_max + padding)
        y_max = min(height, y_max + padding)


        # ----------------------------------------------------
        # CROP HAND
        # ----------------------------------------------------

        hand_crop = frame[
            y_min:y_max,
            x_min:x_max
        ]


        if hand_crop.size > 0:

            # ------------------------------------------------
            # BGR → RGB
            # ------------------------------------------------

            hand_rgb = cv2.cvtColor(
                hand_crop,
                cv2.COLOR_BGR2RGB
            )


            # ------------------------------------------------
            # RESIZE TO 64 × 64
            # ------------------------------------------------

            hand_resized = cv2.resize(
                hand_rgb,
                (IMG_SIZE, IMG_SIZE)
            )


            # ------------------------------------------------
            # IMPORTANT
            # ------------------------------------------------
            # DO NOT divide by 255 here.
            #
            # Training model already contains:
            #
            # layers.Rescaling(1.0 / 255)
            #
            # Therefore model itself performs normalization.
            # ------------------------------------------------


            # ------------------------------------------------
            # ADD BATCH DIMENSION
            #
            # (64, 64, 3)
            #        ↓
            # (1, 64, 64, 3)
            # ------------------------------------------------

            input_image = np.expand_dims(
                hand_resized,
                axis=0
            )


            # ------------------------------------------------
            # PREDICTION
            # ------------------------------------------------

            prediction = model.predict(
                input_image,
                verbose=0
            )

            predicted_index = int(
                np.argmax(prediction[0])
            )

            confidence = float(
                prediction[0][predicted_index]
            )

            predicted_class = classes[
                predicted_index
            ]


            # ------------------------------------------------
            # DRAW HAND BOX
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (x_min, y_min),
                (x_max, y_max),
                (0, 255, 0),
                2
            )


            # ------------------------------------------------
            # DISPLAY PREDICTION
            # ------------------------------------------------

            text = (
                f"{predicted_class} "
                f"({confidence * 100:.1f}%)"
            )

            cv2.putText(
                frame,
                text,
                (x_min, max(35, y_min - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )


    # ========================================================
    # NO HAND FOUND
    # ========================================================

    else:

        cv2.putText(
            frame,
            "No hand detected",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    # ========================================================
    # SHOW WEBCAM
    # ========================================================

    cv2.imshow(
        "ASL Sign Language Recognition",
        frame
    )


    # --------------------------------------------------------
    # PRESS Q TO QUIT
    # --------------------------------------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
detector.close()

print("Program stopped.")