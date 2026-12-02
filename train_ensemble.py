import os
import tensorflow as tf
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
import pickle

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = "asl_dataset/asl_alphabet_train/asl_alphabet_train"
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS = 30

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space"
]

NUM_CLASSES = len(CLASSES)

print("========================================")
print("ENSEMBLE ASL TRAINING")
print("========================================")
print("Dataset:", DATASET_DIR)
print("Classes:", NUM_CLASSES)
print("Image size:", IMG_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)
print()


# ============================================================
# DATA AUGMENTATION
# ============================================================

def get_augmentation():
    return keras.Sequential([
        layers.RandomZoom(height_factor=(-0.12, 0.12), width_factor=(-0.12, 0.12)),
        layers.RandomTranslation(height_factor=0.10, width_factor=0.10),
        layers.RandomRotation(0.06),
        layers.RandomBrightness(factor=0.20),
        layers.RandomContrast(factor=0.20),
        layers.RandomFlip(mode='horizontal'),
    ], name="augmentation")


# ============================================================
# MODEL ARCHITECTURES FOR ENSEMBLE
# ============================================================

def create_model_v1():
    """Lightweight CNN"""
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = get_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    return keras.Model(inputs, outputs, name="model_v1")


def create_model_v2():
    """Medium CNN with more filters"""
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = get_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Conv2D(256, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.35)(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    return keras.Model(inputs, outputs, name="model_v2")


def create_model_v3():
    """Deep CNN with different kernel sizes"""
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = get_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255.0)(x)
    
    # Mixed kernel sizes
    x = layers.Conv2D(32, (5, 5), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(64, (5, 5), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    return keras.Model(inputs, outputs, name="model_v3")


def create_transfer_model():
    """Transfer learning with MobileNetV2"""
    base_model = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights='imagenet',
        pooling='avg'
    )
    base_model.trainable = False
    
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    x = get_augmentation()(inputs)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(NUM_CLASSES, activation='softmax')(x)
    
    return keras.Model(inputs, outputs, name="transfer_model")


# ============================================================
# ENSEMBLE MODEL
# ============================================================

def create_ensemble():
    """Create ensemble of multiple models"""
    
    # Create individual models
    model1 = create_model_v1()
    model2 = create_model_v2()
    model3 = create_model_v3()
    model4 = create_transfer_model()
    
    # Compile individual models
    for model in [model1, model2, model3, model4]:
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
    
    # Ensemble inputs and outputs
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
    
    # Get predictions from each model
    y1 = model1(inputs)
    y2 = model2(inputs)
    y3 = model3(inputs)
    y4 = model4(inputs)
    
    # Average predictions (soft voting)
    outputs = layers.Average()([y1, y2, y3, y4])
    
    ensemble = keras.Model(inputs=inputs, outputs=outputs, name="ensemble")
    
    return ensemble, [model1, model2, model3, model4]


# ============================================================
# LOAD DATASET
# ============================================================

def load_datasets():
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
    
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)
    
    return train_ds, val_ds


# ============================================================
# TRAINING FUNCTIONS
# ============================================================

def train_individual_models(train_ds, val_ds):
    """Train each model individually"""
    
    models = [
        create_model_v1(),
        create_model_v2(),
        create_model_v3(),
        create_transfer_model()
    ]
    
    model_names = ["model_v1", "model_v2", "model_v3", "transfer_model"]
    
    trained_models = []
    
    for i, (model, name) in enumerate(zip(models, model_names)):
        print(f"\n{'='*60}")
        print(f"Training {name} ({i+1}/4)")
        print(f"{'='*60}")
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                f"ensemble_{name}.keras",
                monitor="val_accuracy",
                save_best_only=True,
                mode="max",
                verbose=1
            ),
            keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=5,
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
        
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=EPOCHS,
            callbacks=callbacks
        )
        
        # Load best model
        model.load_weights(f"ensemble_{name}.keras")
        trained_models.append(model)
        
        # Print final accuracy
        val_acc = max(history.history['val_accuracy'])
        print(f"{name} - Best Val Accuracy: {val_acc*100:.2f}%")
    
    return trained_models


def train_ensemble(train_ds, val_ds):
    """Train ensemble model"""
    
    print("\n" + "="*60)
    print("TRAINING ENSEMBLE MODEL")
    print("="*60)
    
    ensemble, individual_models = create_ensemble()
    
    # First train individual models
    print("\nPhase 1: Training individual models...")
    trained_models = train_individual_models(train_ds, val_ds)
    
    # Load weights into ensemble
    print("\nPhase 2: Creating ensemble with trained models...")
    for i, trained_model in enumerate(trained_models):
        individual_models[i].set_weights(trained_model.get_weights())
    
    # Evaluate ensemble
    print("\nPhase 3: Evaluating ensemble performance...")
    
    # Test on validation set
    val_accuracy = tf.keras.metrics.CategoricalAccuracy()
    
    for x_batch, y_batch in val_ds:
        # Get ensemble predictions
        ensemble_pred = ensemble(x_batch, training=False)
        val_accuracy.update_state(y_batch, ensemble_pred)
    
    ensemble_acc = val_accuracy.result().numpy()
    print(f"\nEnsemble Validation Accuracy: {ensemble_acc*100:.2f}%")
    
    # Compare with individual models
    print("\nIndividual Model Accuracies:")
    for i, model in enumerate(trained_models):
        individual_acc = tf.keras.metrics.CategoricalAccuracy()
        for x_batch, y_batch in val_ds:
            pred = model(x_batch, training=False)
            individual_acc.update_state(y_batch, pred)
        print(f"Model {i+1}: {individual_acc.result().numpy()*100:.2f}%")
    
    # Save ensemble configuration
    ensemble_config = {
        'model_names': ['model_v1', 'model_v2', 'model_v3', 'transfer_model'],
        'ensemble_accuracy': float(ensemble_acc),
        'image_size': IMG_SIZE,
        'classes': CLASSES
    }
    
    with open('ensemble_config.pkl', 'wb') as f:
        pickle.dump(ensemble_config, f)
    
    print("\nEnsemble configuration saved to ensemble_config.pkl")
    print("Individual models saved as ensemble_*.keras")
    
    return ensemble, trained_models


# ============================================================
# ENSEMBLE INFERENCE CLASS
# ============================================================

class EnsembleASLClassifier:
    """Class for ensemble inference"""
    
    def __init__(self, model_paths, config_path='ensemble_config.pkl'):
        self.models = []
        self.config = self.load_config(config_path)
        
        for path in model_paths:
            model = keras.models.load_model(path)
            self.models.append(model)
        
        print(f"Loaded {len(self.models)} models for ensemble")
    
    def load_config(self, config_path):
        with open(config_path, 'rb') as f:
            return pickle.load(f)
    
    def predict(self, image):
        """Make ensemble prediction"""
        predictions = []
        
        for model in self.models:
            pred = model.predict(image, verbose=0)
            predictions.append(pred)
        
        # Average predictions
        ensemble_pred = np.mean(predictions, axis=0)
        
        return ensemble_pred
    
    def predict_class(self, image):
        """Get predicted class and confidence"""
        pred = self.predict(image)
        predicted_index = np.argmax(pred[0])
        confidence = float(pred[0][predicted_index])
        predicted_class = self.config['classes'][predicted_index]
        
        return predicted_class, confidence


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    
    # Load datasets
    train_ds, val_ds = load_datasets()
    
    print("\nChoose option:")
    print("1. Train ensemble model")
    print("2. Test ensemble inference")
    
    choice = input("\nEnter choice (1/2): ").strip()
    
    if choice == "1":
        ensemble, trained_models = train_ensemble(train_ds, val_ds)
        print("\nEnsemble training complete!")
        
    elif choice == "2":
        # Test ensemble inference
        model_paths = [
            'ensemble_model_v1.keras',
            'ensemble_model_v2.keras', 
            'ensemble_model_v3.keras',
            'ensemble_transfer_model.keras'
        ]
        
        try:
            classifier = EnsembleASLClassifier(model_paths)
            print("Ensemble classifier ready for inference!")
            
            # Test with sample from validation set
            for x_batch, y_batch in val_ds.take(1):
                sample_image = x_batch[0:1]
                predicted_class, confidence = classifier.predict_class(sample_image)
                print(f"\nTest prediction: {predicted_class} ({confidence*100:.1f}%)")
                
        except Exception as e:
            print(f"Error loading ensemble: {e}")
            print("Please train the ensemble first (option 1)")
    
    else:
        print("Invalid choice. Exiting.")