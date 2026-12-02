import os
import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = "asl_dataset/asl_alphabet_train/asl_alphabet_train"
IMG_SIZE = (128, 128)  # Increased from 64x64 for better detail
BATCH_SIZE = 64
EPOCHS = 50
BASE_LEARNING_RATE = 0.0001

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space"
]

NUM_CLASSES = len(CLASSES)

print("========================================")
print("OPTIMIZED ASL TRAINING")
print("========================================")
print("Dataset:", DATASET_DIR)
print("Classes:", NUM_CLASSES)
print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print()


# ============================================================
# ADVANCED DATA AUGMENTATION
# ============================================================

def get_advanced_augmentation():
    """Realistic webcam-style augmentation with diverse variations"""
    return keras.Sequential([
        # Spatial augmentations
        layers.RandomZoom(
            height_factor=(-0.15, 0.15),
            width_factor=(-0.15, 0.15),
            fill_mode='reflect'
        ),
        layers.RandomTranslation(
            height_factor=0.12,
            width_factor=0.12,
            fill_mode='reflect'
        ),
        layers.RandomRotation(
            0.08,
            fill_mode='reflect'
        ),
        
        # Lighting augmentations (realistic webcam conditions)
        layers.RandomBrightness(
            factor=0.25
        ),
        layers.RandomContrast(
            factor=0.25
        ),
        
        # Color variations
        layers.RandomHue(
            factor=0.1
        ),
        layers.RandomSaturation(
            factor=0.2
        ),
        
        # Add noise simulation
        layers.GaussianNoise(
            stddev=0.01
        ),
        
        # Small random flip (only horizontal, as signs are orientation-sensitive)
        layers.RandomFlip(
            mode='horizontal'
        ),
    ], name="advanced_augmentation")


# ============================================================
# IMPROVED CNN ARCHITECTURE
# ============================================================

def create_improved_cnn():
    """Deeper CNN with batch normalization and residual connections"""
    
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    
    # Data augmentation
    x = get_advanced_augmentation()(inputs)
    
    # Normalization
    x = layers.Rescaling(1.0 / 255.0)(x)
    
    # Initial convolution
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Block 2
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # Block 3
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)
    
    # Block 4
    x = layers.Conv2D(512, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(512, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.4)(x)
    
    # Classifier
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="improved_cnn")
    return model


# ============================================================
# TRANSFER LEARNING MODEL
# ============================================================

def create_transfer_learning_model():
    """Use MobileNetV2 as feature extractor with fine-tuning"""
    
    # Load pre-trained MobileNetV2
    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    
    # Freeze base model initially
    base_model.trainable = False
    
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    
    # Data augmentation
    x = get_advanced_augmentation()(inputs)
    
    # Preprocessing for MobileNetV2
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    
    # Feature extraction
    x = base_model(x, training=False)
    
    # Custom classifier head
    x = layers.Dense(512, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="mobilenet_transfer")
    return model, base_model


# ============================================================
# LOAD DATASET
# ============================================================

def load_datasets():
    """Load and prepare training and validation datasets"""
    
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        validation_split=0.2,
        subset="training",
        seed=42
    )
    
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATASET_DIR,
        labels="inferred",
        label_mode="categorical",
        class_names=CLASSES,
        image_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
        validation_split=0.2,
        subset="validation",
        seed=42
    )
    
    # Performance optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    
    return train_ds, val_ds


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_improved_cnn():
    """Train the improved CNN architecture"""
    
    print("Training Improved CNN Architecture")
    print("=" * 50)
    
    model = create_improved_cnn()
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=BASE_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()
    
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            "asl_model_optimized_cnn.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )
    
    return model, history


def train_transfer_learning():
    """Train transfer learning model with fine-tuning"""
    
    print("Training Transfer Learning Model (MobileNetV2)")
    print("=" * 50)
    
    model, base_model = create_transfer_learning_model()
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=BASE_LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    model.summary()
    
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            "asl_model_optimized_transfer.keras",
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    # Phase 1: Train only the classifier head
    print("\nPhase 1: Training classifier head...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=callbacks
    )
    
    # Phase 2: Fine-tune the base model
    print("\nPhase 2: Fine-tuning base model...")
    base_model.trainable = True
    
    # Freeze early layers, fine-tune later layers
    for layer in base_model.layers[:100]:
        layer.trainable = False
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=BASE_LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    
    fine_tune_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS - 15,
        callbacks=callbacks
    )
    
    return model, history, fine_tune_history


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    
    import sys
    
    # Load datasets
    train_ds, val_ds = load_datasets()
    
    # Command line argument or default to transfer learning (option 2)
    if len(sys.argv) > 1:
        choice = sys.argv[1]
    else:
        choice = "2"  # Default to transfer learning
        print("No argument provided, using default: Transfer Learning (MobileNetV2)")
    
    print(f"Training approach: {choice}")
    
    if choice == "1":
        model, history = train_improved_cnn()
        
    elif choice == "2":
        model, history, fine_tune_history = train_transfer_learning()
        
    elif choice == "3":
        print("\n" + "="*60)
        print("TRAINING BOTH MODELS FOR COMPARISON")
        print("="*60)
        
        # Train improved CNN
        print("\n--- Training Improved CNN ---")
        cnn_model, cnn_history = train_improved_cnn()
        
        # Train transfer learning
        print("\n--- Training Transfer Learning Model ---")
        transfer_model, transfer_history, transfer_fine_tune = train_transfer_learning()
        
        # Compare results
        print("\n" + "="*60)
        print("FINAL COMPARISON")
        print("="*60)
        
        cnn_val_acc = max(cnn_history.history['val_accuracy'])
        transfer_val_acc = max(transfer_history.history['val_accuracy'])
        
        print(f"Improved CNN - Best Val Accuracy: {cnn_val_acc*100:.2f}%")
        print(f"Transfer Learning - Best Val Accuracy: {transfer_val_acc*100:.2f}%")
        
        if transfer_val_acc > cnn_val_acc:
            print(f"\nTransfer Learning is better by {(transfer_val_acc - cnn_val_acc)*100:.2f}%")
            print("Recommended: asl_model_optimized_transfer.keras")
        else:
            print(f"\nImproved CNN is better by {(cnn_val_acc - transfer_val_acc)*100:.2f}%")
            print("Recommended: asl_model_optimized_cnn.keras")
    
    else:
        print("Invalid choice. Using default: Transfer Learning")
        model, history, fine_tune_history = train_transfer_learning()
    
    print("\nTraining complete!")