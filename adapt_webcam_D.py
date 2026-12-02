import os
import shutil
import tensorflow as tf


# ============================================================
# CONFIGURATION
# ============================================================

# Original ASL dataset
BASE_DATASET = "asl_dataset/asl_alphabet_train/asl_alphabet_train"

# Fresh webcam images of D
WEBCAM_D = "webcam_data/D"

# Temporary adaptation dataset
ADAPT_DATASET = "webcam_adaptation"

# Original trained model
MODEL_PATH = "asl_model_webcam.keras"

# New adapted model
OUTPUT_MODEL = "asl_model_webcam_adapted_v2.keras"

# Model input size
IMG_SIZE = (64, 64)

# Number of images processed at once
BATCH_SIZE = 32

# Small number of epochs to avoid overfitting
EPOCHS = 5


# ============================================================
# CREATE ADAPTATION DATASET
# ============================================================

print("=" * 60)
print("CREATING WEBCAM ADAPTATION DATASET")
print("=" * 60)

# Delete old temporary adaptation dataset
if os.path.exists(ADAPT_DATASET):
    shutil.rmtree(ADAPT_DATASET)

os.makedirs(ADAPT_DATASET)


# ============================================================
# GET ALL 29 CLASSES
# ============================================================

classes = [
    name
    for name in os.listdir(BASE_DATASET)
    if os.path.isdir(os.path.join(BASE_DATASET, name))
]

classes.sort()

print("Classes:", len(classes))


# ============================================================
# COPY 100 ORIGINAL DATASET IMAGES PER CLASS
# ============================================================
#
# We use only 100 images from every class.
#
# This gives us:
#
# 29 classes × 100 images = 2900 original images
#
# Then webcam D images are added separately.
#
# ============================================================

for cls in classes:

    source = os.path.join(BASE_DATASET, cls)
    destination = os.path.join(ADAPT_DATASET, cls)

    os.makedirs(destination)

    files = [
        f
        for f in os.listdir(source)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    files.sort()

    # Copy only first 100 original images
    for f in files[:100]:

        shutil.copy2(
            os.path.join(source, f),
            os.path.join(destination, f)
        )


# ============================================================
# ADD WEBCAM D IMAGES
# ============================================================
#
# These images are important because they represent the
# actual webcam environment where the model is failing.
#
# Example:
#
# Original D images = 100
# Webcam D images   = 150
# Total D           = 250
#
# ============================================================

destination = os.path.join(
    ADAPT_DATASET,
    "D"
)

d_files = [
    f
    for f in os.listdir(WEBCAM_D)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
]

print()
print("Webcam D images:", len(d_files))

for f in d_files:

    shutil.copy2(
        os.path.join(WEBCAM_D, f),
        os.path.join(destination, "WEBCAM_" + f)
    )


# ============================================================
# SHOW DATASET COUNTS
# ============================================================

print()
print("=" * 60)
print("ADAPTATION DATASET")
print("=" * 60)

for cls in classes:

    folder = os.path.join(
        ADAPT_DATASET,
        cls
    )

    count = len([
        f
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])

    print(f"{cls:8s}: {count}")


# ============================================================
# LOAD DATASET
# ============================================================

train_data = tf.keras.utils.image_dataset_from_directory(

    ADAPT_DATASET,

    # Resize every image to model input size
    image_size=IMG_SIZE,

    # Batch size
    batch_size=BATCH_SIZE,

    # One-hot encoded labels
    label_mode="categorical",

    # Shuffle training data
    shuffle=True,

    # IMPORTANT:
    # Keep exactly the same class order as asl_classes.txt
    class_names=classes
)


# ============================================================
# IMPORTANT NORMALIZATION NOTE
# ============================================================
#
# DO NOT do:
#
# image / 255.0
#
# here.
#
# The trained model already contains:
#
# Rescaling(1/255)
#
# Therefore the model itself will normalize the images.
#
# ============================================================


# ============================================================
# LOAD ORIGINAL MODEL
# ============================================================

print()
print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("Loaded:", MODEL_PATH)
print("Input:", model.input_shape)
print("Output:", model.output_shape)


# ============================================================
# FREEZE EARLY LAYERS
# ============================================================
#
# We do NOT want to destroy the features learned from the
# original 87,000-image ASL dataset.
#
# Therefore all layers are frozen first.
#
# ============================================================

for layer in model.layers:
    layer.trainable = False


# ============================================================
# TRAIN ONLY CLASSIFIER LAYERS
# ============================================================
#
# Last two layers:
#
# dropout
# dense_1
#
# These layers are allowed to adapt to the webcam appearance.
#
# ============================================================

model.layers[-2].trainable = True
model.layers[-1].trainable = True


print()
print("Trainable layers:")

for layer in model.layers:

    if layer.trainable:
        print("  ", layer.name)


# ============================================================
# COMPILE MODEL
# ============================================================

model.compile(

    # Very small learning rate.
    # This prevents large changes to the original model.
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=1e-5
    ),

    loss="categorical_crossentropy",

    metrics=["accuracy"]
)


# ============================================================
# SAVE BEST MODEL
# ============================================================

checkpoint = tf.keras.callbacks.ModelCheckpoint(

    OUTPUT_MODEL,

    # Save model with best training accuracy
    monitor="accuracy",

    save_best_only=True,

    mode="max",

    verbose=1
)


# ============================================================
# START ADAPTATION TRAINING
# ============================================================

print()
print("=" * 60)
print("STARTING CORRECTED WEBCAM ADAPTATION")
print("=" * 60)

model.fit(

    train_data,

    epochs=EPOCHS,

    callbacks=[checkpoint]
)


# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    OUTPUT_MODEL
)


# ============================================================
# COMPLETE
# ============================================================

print()
print("=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print()
print("New model:")
print(OUTPUT_MODEL)

print()
print("Original model unchanged:")
print(MODEL_PATH)