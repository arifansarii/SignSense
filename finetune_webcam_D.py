import os
import numpy as np
import tensorflow as tf

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = "asl_model_webcam.keras"
DATA_DIR = "webcam_data"

IMG_SIZE = (64, 64)
BATCH_SIZE = 16
EPOCHS = 5

OUTPUT_MODEL = "asl_model_webcam_D.keras"


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 50)
print("D WEBCAM FINE-TUNING")
print("=" * 50)

model = tf.keras.models.load_model(MODEL_PATH)

print("Loaded:", MODEL_PATH)
print("Input:", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# DATASET
# ============================================================

datagen = ImageDataGenerator(
    rescale=1.0 / 255.0,
    rotation_range=8,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.08,
    brightness_range=(0.8, 1.2),
    horizontal_flip=False
)


train_data = datagen.flow_from_directory(
    DATA_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=True
)


print()
print("Classes found:")
print(train_data.class_indices)

print()
print("Images:", train_data.samples)


# ============================================================
# IMPORTANT
# ============================================================

# Freeze almost all layers.
# Only train final classification layer.

for layer in model.layers:
    layer.trainable = False

# Find final Dense layer
model.layers[-1].trainable = True


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)


# ============================================================
# CHECKPOINT
# ============================================================

checkpoint = ModelCheckpoint(
    OUTPUT_MODEL,
    monitor="accuracy",
    save_best_only=True,
    mode="max",
    verbose=1
)


# ============================================================
# TRAIN
# ============================================================

print()
print("=" * 50)
print("STARTING D FINE-TUNING")
print("=" * 50)

model.fit(
    train_data,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)


# ============================================================
# SAVE
# ============================================================

model.save(OUTPUT_MODEL)

print()
print("=" * 50)
print("DONE")
print("=" * 50)

print("Saved model:")
print(OUTPUT_MODEL)