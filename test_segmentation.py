import cv2
import numpy as np

cam = cv2.VideoCapture(0)

if not cam.isOpened():
    print("Camera open nahi hua.")
    exit()

x, y, w, h = 300, 100, 300, 300

print("Camera ready.")
print("Green box ke andar hand rakho.")
print("Q = Quit")

while True:
    ret, frame = cam.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame = cv2.resize(frame, (640, 480))

    # ROI
    roi = frame[y:y+h, x:x+w]

    # HSV
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # Skin segmentation
    lower = np.array([0, 20, 40], dtype=np.uint8)
    upper = np.array([25, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower, upper)

    # Remove noise
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Fill gaps
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Slight blur
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Final black/white
    _, mask = cv2.threshold(
        mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Show ROI
    cv2.rectangle(
        frame,
        (x, y),
        (x+w, y+h),
        (0, 255, 0),
        2
    )

    cv2.imshow("Camera", frame)
    cv2.imshow("Raw Threshold", mask)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

cam.release()
cv2.destroyAllWindows()