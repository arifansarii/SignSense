import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIG
# ============================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Model selection - change this to use different models
MODEL_CHOICES = {
    "1": ("Original Model (64x64)", "asl_model.keras", 64),
}

DEFAULT_MODEL = "1"  # Change this to set default model (1 = original model - working well)

MODEL_PATH = os.path.join(SCRIPT_DIR, MODEL_CHOICES[DEFAULT_MODEL][1])
CLASS_PATH = os.path.join(SCRIPT_DIR, "asl_classes.txt")
HAND_MODEL_PATH = os.path.join(SCRIPT_DIR, "hand_landmarker.task")

IMG_SIZE = MODEL_CHOICES[DEFAULT_MODEL][2]  # Will be updated based on model choice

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
DETECTION_TIME = 3.0           # 3 seconds required for confirmation


# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_key):
    """Load model based on user choice"""
    global MODEL_PATH, IMG_SIZE
    
    if model_key not in MODEL_CHOICES:
        print(f"Invalid choice. Using default model.")
        model_key = DEFAULT_MODEL
    
    model_name, model_filename, img_size = MODEL_CHOICES[model_key]
    MODEL_PATH = os.path.join(SCRIPT_DIR, model_filename)
    IMG_SIZE = img_size
    
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model file not found: {MODEL_PATH}")
        print("Available models:")
        for key, (name, path, size) in MODEL_CHOICES.items():
            full_path = os.path.join(SCRIPT_DIR, path)
            exists = "✓" if os.path.exists(full_path) else "✗"
            print(f"  {exists} {key}: {name} ({path})")
        return None
    
    model = tf.keras.models.load_model(MODEL_PATH)
    print(f"Model loaded: {model_name}")
    print(f"Model input shape: {model.input_shape}")
    print(f"Image size: {IMG_SIZE}x{IMG_SIZE}")
    
    return model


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
# MODEL SELECTION
# ============================================================

print("\n" + "="*60)
print("AVAILABLE MODELS")
print("="*60)
for key, (name, path, size) in MODEL_CHOICES.items():
    full_path = os.path.join(SCRIPT_DIR, path)
    exists = "[OK]" if os.path.exists(full_path) else "[MISSING]"
    print(f"{exists} {key}: {name} ({size}x{size})")

print(f"\nCurrent default: {MODEL_CHOICES[DEFAULT_MODEL][0]}")
print("Press 1-4 during runtime to switch models")

# Load default model
model = load_model(DEFAULT_MODEL)
if model is None:
    print("Failed to load model. Exiting.")
    detector.close()
    exit()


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
print("Press 1-4 to switch models.")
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
        # CROP SIZE CALCULATION
        # ====================================================

        box_size = max(
            hand_width,
            hand_height
        )

        # Ensure minimum crop size
        min_crop_size = 50
        if box_size < min_crop_size:
            box_size = min_crop_size

        # ----------------------------------------------------
        # CREATE SQUARE CROP
        # ----------------------------------------------------

        half_size = box_size // 2

        crop_x1 = center_x - half_size
        crop_y1 = center_y - half_size

        crop_x2 = center_x + half_size
        crop_y2 = center_y + half_size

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
            # DEBUG INFORMATION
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
            # DISPLAY MODEL INFO
            # =================================================

            model_info = MODEL_CHOICES[DEFAULT_MODEL][0]
            cv2.putText(
                frame,
                f"Model: {model_info}",
                (20, 200),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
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


    # ========================================================
    # DISPLAY FRAME
    # ========================================================

    cv2.imshow(
        "ASL Sign Language Recognition - Optimized",
        frame
    )


    # --------------------------------------------------------
    # KEYBOARD CONTROLS
    # --------------------------------------------------------

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break
    elif key == ord('c'):
        current_word = ""
        print("Current word cleared")
    elif key == ord('s'):
        full_sentence = ""
        current_word = ""
        print("Full sentence cleared")
    elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
        model_key = chr(key)
        new_model = load_model(model_key)
        if new_model is not None:
            model = new_model
            print(f"Switched to model: {MODEL_CHOICES[model_key][0]}")


# ============================================================
# CLEANUP
# ============================================================

cap.release()
cv2.destroyAllWindows()
detector.close()

print("Program stopped.")