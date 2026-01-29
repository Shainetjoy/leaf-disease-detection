"""
Train Plant Disease Detection Model using MobileNet Transfer Learning
Adapted from Colab notebook for local dataset
"""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os
import json
import matplotlib.pyplot as plt
import numpy as np

# Set random seed for reproducibility
tf.random.set_seed(42)

# Configuration
DATASET_DIR = "dataset"
IMAGE_SIZE = 224  # MobileNet standard size
BATCH_SIZE = 32
EPOCHS = 25
VALIDATION_SPLIT = 0.2

print("="*60)
print("PLANT DISEASE DETECTION - MobileNet Transfer Learning")
print("="*60)

# Create train/validation split directories if needed
# For now, we'll use ImageDataGenerator with validation_split
print("\nSetting up data generators...")

# Training data generator with augmentation
train_datagen = keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=VALIDATION_SPLIT,
    shear_range=0.2,
    zoom_range=0.2,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    fill_mode="nearest"
)

# Training data
train_data = train_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    seed=42
)

# Validation data generator (no augmentation)
val_datagen = keras.preprocessing.image.ImageDataGenerator(
    rescale=1.0/255.0,
    validation_split=VALIDATION_SPLIT
)

# Validation data
val_data = val_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    seed=42
)

# Get class names
categories = list(train_data.class_indices.keys())
num_classes = len(categories)

print(f"\nNumber of classes: {num_classes}")
print(f"Classes: {categories}")
print(f"Training samples: {train_data.samples}")
print(f"Validation samples: {val_data.samples}")

# Save class names
with open('class_names.json', 'w') as f:
    json.dump(categories, f, indent=2)
print("\nClass names saved to class_names.json")

# Build MobileNet model
print("\n" + "="*60)
print("Building MobileNet Model...")
print("="*60)

# Load MobileNet base model (pre-trained on ImageNet)
base_model = keras.applications.MobileNet(
    weights="imagenet",
    include_top=False,
    input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3)
)

# Freeze base model
base_model.trainable = False

# Build custom classifier on top
inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.2)(x)
x = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

model = keras.Model(inputs=inputs, outputs=x, name="PlantDisease_MobileNet")

# Display model summary
model.summary()

# Compile model
print("\nCompiling model...")
optimizer = keras.optimizers.Adam(learning_rate=0.001)
model.compile(
    optimizer=optimizer,
    loss=keras.losses.CategoricalCrossentropy(from_logits=False),  # False because we use softmax
    metrics=[keras.metrics.CategoricalAccuracy(), 'accuracy']
)

# Callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'plant_disease_mobilenet_best.h5',
        save_best_only=True,
        monitor='val_accuracy',
        mode='max',
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=5,
        restore_best_weights=True,
        verbose=1
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=3,
        min_lr=0.0001,
        verbose=1
    )
]

# Calculate steps
steps_per_epoch = train_data.samples // BATCH_SIZE
validation_steps = val_data.samples // BATCH_SIZE

print(f"\nSteps per epoch: {steps_per_epoch}")
print(f"Validation steps: {validation_steps}")

# Train the model
print("\n" + "="*60)
print("Starting Training...")
print("="*60)

history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps,
    callbacks=callbacks,
    verbose=1
)

# Save final model
print("\nSaving final model...")
model.save('plant_disease_mobilenet_final.h5')
print("Model saved as 'plant_disease_mobilenet_final.h5'")

# Evaluate model
print("\n" + "="*60)
print("Evaluating Model...")
print("="*60)

# Load best model
best_model = keras.models.load_model('plant_disease_mobilenet_best.h5')

# Evaluate
val_loss, val_categorical_acc, val_acc = best_model.evaluate(val_data, verbose=1)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_acc:.4f}")

# Plot training history
print("\nGenerating training plots...")

# Loss plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history.history['loss'], 'r-', label='Training Loss')
plt.plot(history.history['val_loss'], 'b-', label='Validation Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Model Loss')
plt.legend()
plt.grid(True)

# Accuracy plot
plt.subplot(1, 2, 2)
plt.plot(history.history['accuracy'], 'r-', label='Training Accuracy')
plt.plot(history.history['val_accuracy'], 'b-', label='Validation Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.title('Model Accuracy')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("Training history saved to 'training_history.png'")

# Print final metrics
print("\n" + "="*60)
print("TRAINING SUMMARY")
print("="*60)
print(f"Final Training Accuracy: {history.history['accuracy'][-1]:.4f}")
print(f"Final Validation Accuracy: {history.history['val_accuracy'][-1]:.4f}")
print(f"Best Validation Accuracy: {max(history.history['val_accuracy']):.4f}")
print("="*60)

print("\nTraining completed successfully!")
print("\nModel files:")
print("  - plant_disease_mobilenet_best.h5 (best model)")
print("  - plant_disease_mobilenet_final.h5 (final epoch model)")

