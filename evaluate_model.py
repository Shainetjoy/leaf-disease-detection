import tensorflow as tf
from tensorflow.keras import layers
import json

# Configuration
MODEL_PATH = 'plant_disease_model.h5'  # Change this to your model path
DATASET_DIR = "dataset"
IMAGE_SIZE = (200, 200)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

print("Loading model...")
# Load the saved model
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")
model.summary()

print("\nLoading validation dataset...")
# Load validation dataset (same configuration as training)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

# Normalize pixel values to [0, 1] (same as training)
normalization_layer = layers.Rescaling(1./255)
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Configure dataset for performance
AUTOTUNE = tf.data.AUTOTUNE
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

# Load class names
try:
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    print(f"\nClass names loaded: {len(class_names)} classes")
except FileNotFoundError:
    print("\nWarning: class_names.json not found. Using dataset class names.")
    class_names = val_ds.class_names

# Evaluate the model
print("\n" + "="*50)
print("Evaluating model on validation dataset...")
print("="*50)

val_loss, val_accuracy = model.evaluate(val_ds, verbose=1)

print("\n" + "="*50)
print("EVALUATION RESULTS")
print("="*50)
print(f"Validation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")
print("="*50)

# Optional: Get predictions for detailed analysis
print("\nGenerating predictions for detailed analysis...")
predictions = model.predict(val_ds)
predicted_classes = tf.argmax(predictions, axis=1)

# Get true labels
true_labels = []
for _, labels in val_ds:
    true_labels.extend(labels.numpy())

# Calculate per-class accuracy
from collections import defaultdict
correct_by_class = defaultdict(int)
total_by_class = defaultdict(int)

for true_label, pred_label in zip(true_labels, predicted_classes.numpy()):
    total_by_class[true_label] += 1
    if true_label == pred_label:
        correct_by_class[true_label] += 1

print("\nPer-class accuracy:")
print("-" * 50)
for class_idx in sorted(total_by_class.keys()):
    accuracy = correct_by_class[class_idx] / total_by_class[class_idx]
    class_name = class_names[class_idx] if class_idx < len(class_names) else f"Class {class_idx}"
    print(f"{class_name:40s}: {accuracy*100:6.2f}% ({correct_by_class[class_idx]}/{total_by_class[class_idx]})")


