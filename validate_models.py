import os
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# CONFIG
# ============================================================

DATASET_DIR = "asl_dataset/asl_alphabet_train/asl_alphabet_train"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32

CLASSES = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z", "del", "nothing", "space"
]

# Models to compare
MODELS = {
    "Original (64x64)": "asl_model.keras",
    "Webcam Adapted": "asl_model_webcam_adapted_v2.keras", 
    "Optimized CNN": "asl_model_optimized_cnn.keras",
    "Transfer Learning": "asl_model_optimized_transfer.keras"
}

print("========================================")
print("MODEL VALIDATION AND COMPARISON")
print("========================================")


# ============================================================
# LOAD TEST DATASET
# ============================================================

def load_test_dataset():
    """Load validation dataset for testing"""
    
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
    val_ds = val_ds.prefetch(AUTOTUNE)
    
    return val_ds


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(model_path, test_ds, model_name):
    """Evaluate a single model"""
    
    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        return None
    
    try:
        print(f"\nEvaluating: {model_name}")
        print(f"Model path: {model_path}")
        
        # Load model
        model = tf.keras.models.load_model(model_path)
        
        # Check if model expects 64x64 or 128x128
        input_shape = model.input_shape
        print(f"Model input shape: {input_shape}")
        
        # Adjust dataset if needed
        if input_shape[1:3] == (64, 64):
            print("Model expects 64x64, resizing test data...")
            # Need to create a new dataset with 64x64
            test_ds_64 = tf.keras.utils.image_dataset_from_directory(
                DATASET_DIR,
                labels="inferred",
                label_mode="categorical",
                class_names=CLASSES,
                image_size=(64, 64),
                batch_size=BATCH_SIZE,
                shuffle=False,
                validation_split=0.2,
                subset="validation",
                seed=42
            )
            test_ds_64 = test_ds_64.prefetch(tf.data.AUTOTUNE)
            test_ds = test_ds_64
        
        # Evaluate
        loss, accuracy = model.evaluate(test_ds, verbose=1)
        
        print(f"Test Loss: {loss:.4f}")
        print(f"Test Accuracy: {accuracy*100:.2f}%")
        
        # Get predictions for detailed analysis
        predictions = []
        true_labels = []
        
        for x_batch, y_batch in test_ds:
            pred = model.predict(x_batch, verbose=0)
            predictions.extend(np.argmax(pred, axis=1))
            true_labels.extend(np.argmax(y_batch.numpy(), axis=1))
        
        # Calculate per-class accuracy
        report = classification_report(
            true_labels, 
            predictions, 
            target_names=CLASSES,
            output_dict=True
        )
        
        return {
            'model_name': model_name,
            'accuracy': accuracy,
            'loss': loss,
            'predictions': predictions,
            'true_labels': true_labels,
            'classification_report': report
        }
        
    except Exception as e:
        print(f"Error evaluating {model_name}: {e}")
        return None


# ============================================================
# COMPARISON AND VISUALIZATION
# ============================================================

def compare_models(results):
    """Compare model performance"""
    
    print("\n" + "="*60)
    print("MODEL COMPARISON SUMMARY")
    print("="*60)
    
    valid_results = [r for r in results if r is not None]
    
    if not valid_results:
        print("No valid results to compare")
        return
    
    # Sort by accuracy
    valid_results.sort(key=lambda x: x['accuracy'], reverse=True)
    
    print(f"\n{'Model':<25} {'Accuracy':<12} {'Loss':<10}")
    print("-" * 50)
    
    for result in valid_results:
        print(f"{result['model_name']:<25} {result['accuracy']*100:>10.2f}% {result['loss']:>9.4f}")
    
    # Best model
    best = valid_results[0]
    print(f"\n🏆 Best Model: {best['model_name']} ({best['accuracy']*100:.2f}%)")
    
    # Plot comparison
    plt.figure(figsize=(12, 6))
    
    model_names = [r['model_name'] for r in valid_results]
    accuracies = [r['accuracy'] * 100 for r in valid_results]
    
    plt.subplot(1, 2, 1)
    plt.bar(model_names, accuracies, color='skyblue')
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy (%)')
    plt.xticks(rotation=45, ha='right')
    plt.ylim([0, 100])
    
    # Per-class accuracy for best model
    plt.subplot(1, 2, 2)
    class_accuracies = [best['classification_report'][cls]['precision'] for cls in CLASSES]
    plt.bar(CLASSES, class_accuracies, color='lightcoral')
    plt.title(f'Per-Class Precision - {best["model_name"]}')
    plt.ylabel('Precision')
    plt.xticks(rotation=90)
    plt.ylim([0, 1])
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    print("\nComparison plot saved as model_comparison.png")
    
    # Confusion matrix for best model
    plot_confusion_matrix(best['true_labels'], best['predictions'], best['model_name'])


def plot_confusion_matrix(true_labels, predictions, model_name):
    """Plot confusion matrix"""
    
    cm = confusion_matrix(true_labels, predictions)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(f'confusion_matrix_{model_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
    print(f"Confusion matrix saved as confusion_matrix_{model_name.replace(' ', '_')}.png")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    
    # Load test dataset
    test_ds = load_test_dataset()
    
    print(f"Test dataset loaded with {len(test_ds)} batches")
    
    # Evaluate all models
    results = []
    for model_name, model_path in MODELS.items():
        result = evaluate_model(model_path, test_ds, model_name)
        results.append(result)
    
    # Compare results
    compare_models(results)
    
    print("\nValidation complete!")