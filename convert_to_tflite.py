"""
Convert Keras Model to TensorFlow Lite Format
Optimized for mobile/edge deployment
"""
import tensorflow as tf
import os

# Configuration
MODEL_PATH = 'plant_disease_mobilenet_best.h5'
TFLITE_MODEL_PATH = 'plant_disease_mobilenet.tflite'
TFLITE_QUANTIZED_PATH = 'plant_disease_mobilenet_quantized.tflite'

print("="*60)
print("CONVERTING MODEL TO TENSORFLOW LITE")
print("="*60)

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print(f"Error: Model file '{MODEL_PATH}' not found!")
    print("Available .h5 files:")
    for file in os.listdir('.'):
        if file.endswith('.h5'):
            print(f"  - {file}")
    exit(1)

print(f"\nLoading model: {MODEL_PATH}")

# Load the Keras model
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")
print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")

# Method 1: Standard TFLite conversion (float32)
print("\n" + "="*60)
print("Converting to TFLite (Standard - Float32)...")
print("="*60)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# Save the standard TFLite model
with open(TFLITE_MODEL_PATH, 'wb') as f:
    f.write(tflite_model)

file_size = os.path.getsize(TFLITE_MODEL_PATH) / (1024 * 1024)  # Size in MB
print(f"✓ Standard TFLite model saved: {TFLITE_MODEL_PATH}")
print(f"  File size: {file_size:.2f} MB")

# Method 2: Quantized TFLite conversion (smaller, faster, slightly less accurate)
print("\n" + "="*60)
print("Converting to TFLite (Quantized - INT8)...")
print("="*60)

converter = tf.lite.TFLiteConverter.from_keras_model(model)
# Enable quantization for smaller file size and faster inference
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_quantized_model = converter.convert()

# Save the quantized TFLite model
with open(TFLITE_QUANTIZED_PATH, 'wb') as f:
    f.write(tflite_quantized_model)

quantized_file_size = os.path.getsize(TFLITE_QUANTIZED_PATH) / (1024 * 1024)  # Size in MB
print(f"✓ Quantized TFLite model saved: {TFLITE_QUANTIZED_PATH}")
print(f"  File size: {quantized_file_size:.2f} MB")
print(f"  Size reduction: {(1 - quantized_file_size/file_size)*100:.1f}%")

print("\n" + "="*60)
print("CONVERSION COMPLETE!")
print("="*60)
print(f"\nStandard TFLite model: {TFLITE_MODEL_PATH} ({file_size:.2f} MB)")
print(f"  - Higher accuracy")
print(f"  - Larger file size")
print(f"  - Use for: Desktop applications, when accuracy is critical")
print(f"\nQuantized TFLite model: {TFLITE_QUANTIZED_PATH} ({quantized_file_size:.2f} MB)")
print(f"  - Slightly lower accuracy (~1-2%)")
print(f"  - Much smaller file size")
print(f"  - Faster inference")
print(f"  - Use for: Mobile apps, edge devices, IoT")

print("\nNext steps:")
print("  1. Test the TFLite model: python test_tflite.py")
print("  2. Use in mobile app or edge device")
print("  3. For Android: Place .tflite file in assets folder")
print("  4. For iOS: Add .tflite file to Xcode project")

