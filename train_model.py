import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import os

# Set random seed for reproducibility
tf.random.set_seed(42)

# Dataset configuration
DATASET_DIR = "dataset"
IMAGE_SIZE = (200, 200)
BATCH_SIZE = 32
VALIDATION_SPLIT = 0.2
EPOCHS = 20

print("Loading dataset...")
# Load training dataset
train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="training",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'  # Integer labels for sparse_categorical_crossentropy
)

# Load validation dataset
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=VALIDATION_SPLIT,
    subset="validation",
    seed=42,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

# Get number of classes and save class names before mapping operations
num_classes = len(train_ds.class_names)
class_names = train_ds.class_names.copy()  # Save a copy before mapping
print(f"\nNumber of classes: {num_classes}")
print(f"Class names: {class_names}")

# Normalize pixel values to [0, 1]
normalization_layer = layers.Rescaling(1./255)
train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y))
val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y))

# Configure dataset for performance
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("\nBuilding model...")
# Build the model
model = tf.keras.models.Sequential([
    # Note the input shape is the desired size of the image 200x 200 with 3 bytes color
    # The first convolution
    tf.keras.layers.Conv2D(16, (3,3), activation='relu', input_shape=(200, 200, 3)),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2, 2),
    # The second convolution
    tf.keras.layers.Conv2D(32, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),    
    tf.keras.layers.MaxPooling2D(2,2),
    # The third convolution
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2,2),
    # The fourth convolution
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2,2),
    # The fifth convolution
    tf.keras.layers.Conv2D(64, (3,3), activation='relu'),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D(2,2),
    # Flatten the results to feed into a dense layer
    tf.keras.layers.Flatten(),
    # 128 neuron in the fully-connected layer
    tf.keras.layers.Dense(128, activation='relu'),
    # Dropout for regularization
    tf.keras.layers.Dropout(0.5),
    # Output neurons for number of classes with the softmax activation
    tf.keras.layers.Dense(num_classes, activation='softmax')
])

# Display model summary
model.summary()

# Compile the model
print("\nCompiling model...")
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Define callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        'plant_disease_model.h5',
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

# Train the model
print("\nStarting training...")
print(f"Training for {EPOCHS} epochs...")
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Save the final model
print("\nSaving final model...")
model.save('plant_disease_model_final.h5')

# Save class names
import json
with open('class_names.json', 'w') as f:
    json.dump(class_names, f, indent=2)

print("\nTraining completed!")
print(f"Model saved as 'plant_disease_model.h5' (best) and 'plant_disease_model_final.h5'")
print(f"Class names saved as 'class_names.json'")

# Print final metrics
final_train_acc = history.history['accuracy'][-1]
final_val_acc = history.history['val_accuracy'][-1]
print(f"\nFinal Training Accuracy: {final_train_acc:.4f}")
print(f"Final Validation Accuracy: {final_val_acc:.4f}")

# Evaluate the best saved model
print("\n" + "="*50)
print("Evaluating the best saved model...")
print("="*50)

# Load the best model
best_model = tf.keras.models.load_model('plant_disease_model.h5')

# Evaluate on validation dataset
print("\nEvaluating on validation dataset...")
val_loss, val_accuracy = best_model.evaluate(val_ds, verbose=1)
print(f"\nValidation Loss: {val_loss:.4f}")
print(f"Validation Accuracy: {val_accuracy:.4f}")

# Also evaluate on training dataset for comparison
print("\nEvaluating on training dataset...")
train_loss, train_accuracy = best_model.evaluate(train_ds, verbose=1)
print(f"\nTraining Loss: {train_loss:.4f}")
print(f"Training Accuracy: {train_accuracy:.4f}")
