import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIG
# ============================================================

import os

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(SCRIPT_DIR, "asl_model.keras")
CLASS_PATH = os.path.join(SCRIPT_DIR, "asl_classes.txt")
HAND_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")

IMG_SIZE = 64

# Confidence threshold for reliable detection
CONFIDENCE_THRESHOLD = 0.7  # 70% confidence required for letter consideration


# ============================================================
# SENTENCE FORMATION VARIABLES
# ============================================================

current_word = ""      # Current building word
full_sentence = ""     # Complete sentence

# Timing variables for 3-second detection (optimized for better UX)
current_detected_letter = ""  # Currently detected letter
detection_start_time = 0      # When current letter detection started
DETECTION_TIME = 3.0           # 3 seconds required for confirmation (reduced from 5s)


# ============================================================
# LOAD MODEL
# ============================================================

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded:", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# LOAD CLASSES
# ============================================================

with open(CLASS_PATH, "r") as f:
    classes = [line.strip() for line in f if line.strip()]

print("Classes:", classes)
print("Number of classes:", len(classes))


# ============================================================
# MEDIAPIPE HAND LANDMARKER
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
    detector.close()
    exit()

print("Webcam started.")
print("Press Q to quit.")
print("Press C to clear current word.")
print("Press S to clear full sentence.")
print("Hold each sign for 3 seconds to add letter.")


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
    # BGR -> RGB FOR MEDIAPIPE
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
    # HAND DETECTION
    # --------------------------------------------------------

    result = detector.detect(mp_image)


    # ========================================================
    # HAND FOUND
    # ========================================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]


        # ----------------------------------------------------
        # LANDMARK COORDINATES
        # ----------------------------------------------------

        x_coordinates = [
            landmark.x for landmark in landmarks
        ]

        y_coordinates = [
            landmark.y for landmark in landmarks
        ]


        # ----------------------------------------------------
        # HAND BOUNDING BOX
        # ----------------------------------------------------

        x_min = int(min(x_coordinates) * width)
        x_max = int(max(x_coordinates) * width)

        y_min = int(min(y_coordinates) * height)
        y_max = int(max(y_coordinates) * height)


        # ----------------------------------------------------
        # HAND CENTER
        # ----------------------------------------------------

        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2


        # ----------------------------------------------------
        # HAND SIZE
        # ----------------------------------------------------

        hand_width = x_max - x_min
        hand_height = y_max - y_min

        # ====================================================
        # HAND POSITIONING GUIDANCE
        # ====================================================

        frame_center_x = width // 2
        frame_center_y = height // 2

        # Check if hand is in optimal position (center of frame)
        distance_from_center = abs(center_x - frame_center_x) + abs(center_y - frame_center_y)
        optimal_position = distance_from_center < 100  # Within 100 pixels of center

        # Draw center crosshair for guidance
        cv2.line(frame, (frame_center_x - 50, frame_center_y), (frame_center_x + 50, frame_center_y), (255, 255, 255), 1)
        cv2.line(frame, (frame_center_x, frame_center_y - 50), (frame_center_x, frame_center_y + 50), (255, 255, 255), 1)

        # Position feedback
        if optimal_position:
            position_text = "✓ Good Position"
            position_color = (0, 255, 0)
        else:
            position_text = "Move hand to center"
            position_color = (0, 165, 255)

        cv2.putText(frame, position_text, (frame_center_x - 80, frame_center_y - 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, position_color, 2)


        # ====================================================
        # IMPORTANT:
        # NO EXTRA PADDING
        # NO MINIMUM 150
        #
        # Crop size = actual hand bounding-box largest side
        # ====================================================

        box_size = max(
            hand_width,
            hand_height
        )


        # ----------------------------------------------------
        # CREATE SQUARE CROP
        # ----------------------------------------------------

        half_size = box_size // 2

        crop_x1 = center_x - half_size
        crop_y1 = center_y - half_size

        crop_x2 = center_x + half_size
        crop_y2 = center_y + half_size

        # ====================================================
        # IMPROVED CROP VALIDATION
        # ====================================================

        # Ensure minimum crop size for better detection
        min_crop_size = 50
        if (crop_x2 - crop_x1) < min_crop_size or (crop_y2 - crop_y1) < min_crop_size:
            # If crop is too small, adjust it
            additional_size = (min_crop_size - (crop_x2 - crop_x1)) // 2
            crop_x1 = max(0, crop_x1 - additional_size)
            crop_x2 = min(width, crop_x2 + additional_size)
            crop_y1 = max(0, crop_y1 - additional_size)
            crop_y2 = min(height, crop_y2 + additional_size)


        # ----------------------------------------------------
        # KEEP CROP INSIDE FRAME
        # ----------------------------------------------------

        crop_x1 = max(0, crop_x1)
        crop_y1 = max(0, crop_y1)

        crop_x2 = min(width, crop_x2)
        crop_y2 = min(height, crop_y2)


        # ----------------------------------------------------
        # DRAW GREEN BOX
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (crop_x1, crop_y1),
            (crop_x2, crop_y2),
            (0, 255, 0),
            2
        )


        # ====================================================
        # CROP HAND
        # ====================================================

        hand_crop = frame[
            crop_y1:crop_y2,
            crop_x1:crop_x2
        ]


        if hand_crop.size > 0:

            # =================================================
            # IMAGE QUALITY CHECK
            # =================================================

            # Calculate brightness of hand crop
            hand_gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(hand_gray)

            # Check if lighting is adequate
            if brightness < 50:
                lighting_status = "Too Dark"
                lighting_color = (0, 0, 255)  # Red
            elif brightness > 200:
                lighting_status = "Too Bright"
                lighting_color = (0, 165, 255)  # Orange
            else:
                lighting_status = "Good Lighting"
                lighting_color = (0, 255, 0)  # Green

            # Display lighting status
            cv2.putText(frame, f"Lighting: {lighting_status}", (20, 250),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, lighting_color, 2)

            # Display brightness value for calibration
            cv2.putText(frame, f"Brightness: {brightness:.0f}", (20, 270),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

            # =================================================
            # BGR -> RGB
            # =================================================

            hand_rgb = cv2.cvtColor(
                hand_crop,
                cv2.COLOR_BGR2RGB
            )


            # =================================================
            # RESIZE TO MODEL SIZE
            # =================================================

            hand_resized = cv2.resize(
                hand_rgb,
                (IMG_SIZE, IMG_SIZE),
                interpolation=cv2.INTER_LINEAR
            )


            # =================================================
            # MODEL INPUT
            # =================================================

            input_image = np.expand_dims(
                hand_resized,
                axis=0
            )


            # =================================================
            # PREDICTION
            # =================================================

            prediction = model.predict(
                input_image,
                verbose=0
            )[0]


            predicted_index = int(
                np.argmax(prediction)
            )

            confidence = float(
                prediction[predicted_index]
            )

            predicted_class = classes[
                predicted_index
            ]


            # =================================================
            # SENTENCE FORMATION LOGIC WITH 3-SECOND TIMING + CONFIDENCE
            # =================================================

            current_time = time.time()

            # Only process if confidence is above threshold
            if confidence >= CONFIDENCE_THRESHOLD:

                if predicted_class == "space":
                    # Space = word complete (immediate action)
                    if current_word:
                        full_sentence += current_word + " "
                        current_word = ""
                    # Reset timing
                    current_detected_letter = ""
                    detection_start_time = 0

                elif predicted_class == "del":
                    # Del = remove last letter (immediate action)
                    current_word = current_word[:-1]
                    # Reset timing
                    current_detected_letter = ""
                    detection_start_time = 0

                elif predicted_class == "nothing":
                    # Nothing = ignore and reset timing
                    current_detected_letter = ""
                    detection_start_time = 0

                else:
                    # Letter detected - check timing logic
                    if predicted_class == current_detected_letter:
                        # Same letter as before - check if 3 seconds passed
                        elapsed_time = current_time - detection_start_time
                        if elapsed_time >= DETECTION_TIME:
                            # 3 seconds completed - add letter to word
                            current_word += predicted_class
                            # Reset timing for next letter
                            current_detected_letter = ""
                            detection_start_time = 0
                            print(f"Letter added: {predicted_class}")
                    else:
                        # New letter detected - start timing
                        current_detected_letter = predicted_class
                        detection_start_time = current_time
                        print(f"Started timing for: {predicted_class}")
            else:
                # Low confidence - reset timing
                current_detected_letter = ""
                detection_start_time = 0


            # =================================================
            # DEBUG INFORMATION (REDUCED FOR SENTENCE MODE)
            # =================================================

            # Only print when confidence is high or special class
            if confidence > 0.8 or predicted_class in ["space", "del", "nothing"]:
                print(f"Detected: {predicted_class} ({confidence * 100:.1f}%)")
                print(f"Current Word: {current_word}")
                print(f"Full Sentence: {full_sentence}")

                # Show timing progress if in detection mode
                if current_detected_letter and detection_start_time > 0:
                    elapsed = current_time - detection_start_time
                    remaining = max(0, DETECTION_TIME - elapsed)
                    print(f"Timing: {elapsed:.1f}s / {DETECTION_TIME}s (remaining: {remaining:.1f}s)")

                print("-" * 40)


            # =================================================
            # MODEL INPUT WINDOW
            # =================================================

            model_input_display = cv2.cvtColor(
                hand_resized,
                cv2.COLOR_RGB2BGR
            )

            model_input_display = cv2.resize(
                model_input_display,
                (320, 320),
                interpolation=cv2.INTER_NEAREST
            )


            cv2.putText(
                model_input_display,
                f"{predicted_class} "
                f"{confidence * 100:.1f}%",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )


            cv2.imshow(
                "Model Input",
                model_input_display
            )


            # =================================================
            # MAIN WINDOW PREDICTION
            # =================================================

            prediction_text = (
                f"{predicted_class} "
                f"{confidence * 100:.1f}%"
            )


            cv2.putText(
                frame,
                prediction_text,
                (
                    crop_x1,
                    max(35, crop_y1 - 10)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )


            # =================================================
            # DISPLAY CURRENT WORD
            # =================================================

            cv2.putText(
                frame,
                f"Word: {current_word}",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 0),
                2
            )


            # =================================================
            # DISPLAY FULL SENTENCE
            # =================================================

            cv2.putText(
                frame,
                f"Sentence: {full_sentence}",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )


            # =================================================
            # DISPLAY TIMING PROGRESS BAR
            # =================================================

            if current_detected_letter and detection_start_time > 0:
                elapsed = current_time - detection_start_time
                progress = min(1.0, elapsed / DETECTION_TIME)
                remaining = max(0, DETECTION_TIME - elapsed)

                # Progress bar dimensions
                bar_width = 300
                bar_height = 20
                bar_x = 20
                bar_y = 300

                # Background bar (gray)
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_width, bar_y + bar_height),
                    (128, 128, 128),
                    -1
                )

                # Progress bar (green)
                progress_width = int(bar_width * progress)
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + progress_width, bar_y + bar_height),
                    (0, 255, 0),
                    -1
                )

                # Border
                cv2.rectangle(
                    frame,
                    (bar_x, bar_y),
                    (bar_x + bar_width, bar_y + bar_height),
                    (255, 255, 255),
                    2
                )

                # Text showing current letter and time
                cv2.putText(
                    frame,
                    f"Holding: {current_detected_letter} ({remaining:.1f}s)",
                    (bar_x, bar_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                # Show confidence for current detection
                cv2.putText(
                    frame,
                    f"Confidence: {confidence * 100:.0f}%",
                    (bar_x, bar_y + bar_height + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )


    # ========================================================
    # NO HAND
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


        # ====================================================
        # STILL DISPLAY CURRENT WORD AND SENTENCE
        # ====================================================

        cv2.putText(
            frame,
            f"Word: {current_word}",
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Sentence: {full_sentence}",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )


        # ====================================================
        # RESET TIMING WHEN NO HAND
        # ====================================================

        current_detected_letter = ""
        detection_start_time = 0


        # ====================================================
        # DISPLAY CONTROLS (NO HAND)
        # ====================================================

        cv2.putText(
            frame,
            "Q=Quit  C=Clear Word  S=Clear Sentence",
            (20, 340),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            frame,
            "Hold each sign for 3 seconds",
            (20, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1
        )


    # ========================================================
    # MAIN WEBCAM WINDOW
    # ========================================================

    cv2.imshow(
        "ASL Sign Language Recognition",
        frame
    )


    # ========================================================
    # KEYBOARD CONTROLS
    # ========================================================

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break
    elif key == ord("c"):
        # Clear current word
        current_word = ""
        current_detected_letter = ""
        detection_start_time = 0
        print("Current word cleared")
    elif key == ord("s"):
        # Clear full sentence
        current_word = ""
        full_sentence = ""
        current_detected_letter = ""
        detection_start_time = 0
        print("Full sentence cleared")


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

detector.close()

print("Program stopped.")
print("=" * 50)
print("FINAL SENTENCE:")
print(full_sentence)
print("=" * 50)

