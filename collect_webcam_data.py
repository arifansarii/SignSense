import cv2
import os
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ============================================================
# CONFIGURATION
# ============================================================

# MediaPipe hand landmark model
HAND_MODEL_PATH = "hand_landmarker.task"

# Folder where D webcam images will be saved
SAVE_DIR = "webcam_data/D"

# Create folder if it doesn't already exist
os.makedirs(SAVE_DIR, exist_ok=True)


# ============================================================
# MEDIAPIPE HAND DETECTOR
# ============================================================

base_options = python.BaseOptions(
    model_asset_path=HAND_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,

    # Detect only one hand
    num_hands=1,

    # Detection confidence
    min_hand_detection_confidence=0.5,

    # Hand presence confidence
    min_hand_presence_confidence=0.5,

    # Tracking confidence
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


print("=" * 60)
print("WEBCAM D DATA COLLECTION - FINAL")
print("=" * 60)
print()

print("D sign banao.")
print("SPACE = image save")
print("Q = quit")
print()

print("IMPORTANT:")
print("1. Hand ko frame ke CENTER me rakho.")
print("2. Pura hand visible hona chahiye.")
print("3. Different positions me D sign banao.")
print("4. Is version me MIRROR OFF hai.")
print()


# ============================================================
# EXISTING IMAGE COUNT
# ============================================================

count = len([
    f
    for f in os.listdir(SAVE_DIR)
    if f.lower().endswith(".jpg")
])

print("Existing images:", count)


# ============================================================
# MAIN WEBCAM LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Frame read nahi hua.")

        break


    # ========================================================
    # IMPORTANT:
    # DO NOT MIRROR THE IMAGE
    # ========================================================
    #
    # Pehle humne:
    #
    # frame = cv2.flip(frame, 1)
    #
    # use kiya tha.
    #
    # Ab hum intentionally mirror OFF rakh rahe hain because
    # dataset/webcam orientation mismatch suspect hai.
    #
    # ========================================================

    # frame = cv2.flip(frame, 1)


    # Get webcam dimensions
    height, width, _ = frame.shape


    # ========================================================
    # CONVERT BGR -> RGB
    # ========================================================

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # Convert OpenCV image to MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )


    # Detect hand
    result = detector.detect(mp_image)


    # Initially there is no crop
    hand_crop = None


    # ========================================================
    # IF HAND DETECTED
    # ========================================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]


        # ----------------------------------------------------
        # GET HAND LANDMARK PIXEL COORDINATES
        # ----------------------------------------------------

        xs = [
            int(lm.x * width)
            for lm in landmarks
        ]

        ys = [
            int(lm.y * height)
            for lm in landmarks
        ]


        # Hand bounding box
        x_min = min(xs)
        x_max = max(xs)

        y_min = min(ys)
        y_max = max(ys)


        # ----------------------------------------------------
        # HAND CENTER
        # ----------------------------------------------------

        center_x = (x_min + x_max) // 2
        center_y = (y_min + y_max) // 2


        # Hand dimensions
        hand_w = x_max - x_min
        hand_h = y_max - y_min


        # ----------------------------------------------------
        # CREATE SQUARE CROP
        # ----------------------------------------------------
        #
        # We add background around the hand so that the crop
        # is not too tight.
        #
        # 1.45 = generous margin around hand.
        #
        # Minimum crop size = 200 pixels.
        #
        # ----------------------------------------------------

        box_size = int(
            max(hand_w, hand_h) * 1.45
        )

        box_size = max(
            box_size,
            200
        )


        # Don't make crop larger than webcam frame
        box_size = min(
            box_size,
            min(width, height)
        )


        # Half of square size
        half = box_size // 2


        # Initial crop coordinates
        x1 = center_x - half
        y1 = center_y - half

        x2 = x1 + box_size
        y2 = y1 + box_size


        # ----------------------------------------------------
        # KEEP CROP INSIDE IMAGE
        # ----------------------------------------------------

        if x1 < 0:

            x2 -= x1
            x1 = 0


        if y1 < 0:

            y2 -= y1
            y1 = 0


        if x2 > width:

            shift = x2 - width

            x1 -= shift
            x2 = width


        if y2 > height:

            shift = y2 - height

            y1 -= shift
            y2 = height


        # Final safety limits
        x1 = max(0, x1)
        y1 = max(0, y1)

        x2 = min(width, x2)
        y2 = min(height, y2)


        # ----------------------------------------------------
        # CREATE HAND CROP
        # ----------------------------------------------------

        hand_crop = frame[
            y1:y2,
            x1:x2
        ]


        # ----------------------------------------------------
        # DRAW CROP BOX ON SCREEN
        # ----------------------------------------------------

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # Instruction
        cv2.putText(
            frame,
            "D - SPACE TO SAVE",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )


    # ========================================================
    # NO HAND DETECTED
    # ========================================================

    else:

        cv2.putText(
            frame,
            "NO HAND DETECTED",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )


    # ========================================================
    # SHOW IMAGE COUNT
    # ========================================================

    cv2.putText(
        frame,
        f"Images: {count}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SHOW WEBCAM WINDOW
    # ========================================================

    cv2.imshow(
        "Collect D - Final",
        frame
    )


    # Read keyboard
    key = cv2.waitKey(1) & 0xFF


    # ========================================================
    # SPACE = SAVE IMAGE
    # ========================================================

    if key == 32:

        # Make sure hand was detected
        if hand_crop is not None and hand_crop.size > 0:


            # ------------------------------------------------
            # RESIZE TO 200x200
            # ------------------------------------------------
            #
            # Original ASL dataset images are 200x200.
            #
            # We therefore save webcam crops at 200x200.
            #
            # The model will later resize them to 64x64.
            #
            # ------------------------------------------------

            image = cv2.resize(
                hand_crop,
                (200, 200),
                interpolation=cv2.INTER_AREA
            )


            # Filename
            filename = os.path.join(
                SAVE_DIR,
                f"D_webcam_{count:04d}.jpg"
            )


            # Save high-quality JPEG
            cv2.imwrite(
                filename,
                image,
                [
                    cv2.IMWRITE_JPEG_QUALITY,
                    95
                ]
            )


            # Increase counter
            count += 1


            print(
                "Saved:",
                filename
            )


    # ========================================================
    # Q = QUIT
    # ========================================================

    elif key == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

detector.close()


# ============================================================
# FINAL MESSAGE
# ============================================================

print()

print("=" * 60)
print("COLLECTION COMPLETE")
print("=" * 60)

print(
    "Total D images:",
    count
)

print(
    "Saved in:",
    SAVE_DIR
)