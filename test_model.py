import tensorflow as tf
import numpy as np
import os
import random

MODEL_PATH = "asl_model.keras"
DATASET = "asl_dataset/asl_alphabet_train/asl_alphabet_train"
IMG_SIZE = 64

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load classes
with open("asl_classes.txt", "r") as f:
    classes = [line.strip() for line in f if line.strip()]

print("Model:", model.input_shape, "->", model.output_shape)
print("Classes:", classes)


def test_class(class_name):

    folder = os.path.join(DATASET, class_name)

    images = [
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    image_name = random.choice(images)
    image_path = os.path.join(folder, image_name)

    print("\n--------------------------------")
    print("Actual class :", class_name)
    print("Image        :", image_name)

    # Load exactly like training pipeline
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(IMG_SIZE, IMG_SIZE),
        color_mode="rgb"
    )

    image = tf.keras.utils.img_to_array(image)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # DO NOT /255
    # Model contains Rescaling(1/255)

    prediction = model.predict(
        image,
        verbose=0
    )[0]

    top_indices = np.argsort(prediction)[-5:][::-1]

    print("\nTop 5 predictions:")

    for index in top_indices:
        print(
            f"{classes[index]:8s} "
            f"{prediction[index] * 100:.2f}%"
        )


test_class("A")
test_class("B")
test_class("C")
test_class("D")
test_class("E")
test_class("F")
test_class("J")