"""
Evaluate MobileNet Model and Generate Confusion Matrix
"""
import tensorflow as tf
from tensorflow import keras
import numpy as np
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# Configuration
MODEL_PATH = 'plant_disease_mobilenet_best.h5'
DATASET_DIR = "dataset"
IMAGE_SIZE = 224
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2

print("="*60)
print("EVALUATING MOBILENET MODEL")
print("="*60)

# Load model
print("\nLoading model...")
model = tf.keras.models.load_model(MODEL_PATH)
model.trainable = False
model.compile()

# Load class names
with open('class_names.json', 'r') as f:
    class_names = json.load(f)

print(f"Model loaded: {MODEL_PATH}")
print(f"Number of classes: {len(class_names)}")

# Load validation data
print("\nLoading validation data...")
val_datagen = keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=VALIDATION_SPLIT
)

val_data = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=42,
    shuffle=False  # Important for confusion matrix
)

# Evaluate model
print("\nEvaluating model...")
val_loss, val_accuracy = model.evaluate(val_data, verbose=1)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f} ({val_accuracy*100:.2f}%)")

# Get predictions
print("\nGenerating predictions...")
predictions = model.predict(val_data, verbose=1)

# Convert predictions to class indices
predicted_classes = np.argmax(predictions, axis=1)
true_classes = val_data.classes

# Classification report
print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(
    true_classes,
    predicted_classes,
    target_names=class_names
))

# Confusion matrix
print("\nGenerating confusion matrix...")
cm = confusion_matrix(y_true=true_classes, y_pred=predicted_classes)

# Plot confusion matrix
plt.figure(figsize=(14, 12))
ax = plt.subplot()
sns.set(font_scale=1.2)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar_kws={'label': 'Count'})
ax.set_xlabel("Predicted Labels", fontsize=14)
ax.set_ylabel("True Labels", fontsize=14)
ax.set_title("Confusion Matrix - Plant Disease Detection", fontsize=16)
ax.xaxis.set_ticklabels(class_names, rotation=45, ha='right')
ax.yaxis.set_ticklabels(class_names, rotation=0)
plt.tight_layout()
plt.savefig("confusion_matrix_mobilenet.png", dpi=150, bbox_inches='tight')
print("Confusion matrix saved to 'confusion_matrix_mobilenet.png'")

# Per-class accuracy
print("\n" + "="*60)
print("PER-CLASS ACCURACY")
print("="*60)
class_correct = np.diag(cm)
class_total = cm.sum(axis=1)

for i, class_name in enumerate(class_names):
    accuracy = class_correct[i] / class_total[i] if class_total[i] > 0 else 0
    print(f"{class_name:50s} {accuracy*100:6.2f}% ({class_correct[i]}/{class_total[i]})")

print("="*60)
print("\nEvaluation completed!")

