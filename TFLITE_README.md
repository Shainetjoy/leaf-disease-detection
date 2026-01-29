# TensorFlow Lite Conversion Guide

Convert your trained MobileNet model to TensorFlow Lite format for mobile/edge deployment.

## What is TensorFlow Lite?

TensorFlow Lite is a lightweight version of TensorFlow designed for mobile and embedded devices. It provides:
- **Smaller file size**: Models are optimized and compressed
- **Faster inference**: Optimized for mobile CPUs/GPUs
- **Lower memory usage**: Perfect for mobile apps
- **Cross-platform**: Works on Android, iOS, Raspberry Pi, etc.

## Files Created

1. **`convert_to_tflite.py`** - Converts Keras model to TFLite
2. **`test_tflite.py`** - Tests the TFLite model
3. **`TFLITE_README.md`** - This guide

## Quick Start

### 1. Convert Model to TFLite

```bash
python convert_to_tflite.py
```

This creates two files:
- **`plant_disease_mobilenet.tflite`** - Standard version (float32, higher accuracy)
- **`plant_disease_mobilenet_quantized.tflite`** - Quantized version (INT8, smaller, faster)

### 2. Test TFLite Model

```bash
python test_tflite.py
```

Or with specific image:
```bash
python test_tflite.py plant_disease_mobilenet.tflite dataset/Potato___Early_blight/Potato___Early_blight1.JPG
```

## Model Types

### Standard TFLite (Float32)
- **File**: `plant_disease_mobilenet.tflite`
- **Size**: ~15-20 MB
- **Accuracy**: Same as original Keras model
- **Use for**: Desktop apps, when accuracy is critical

### Quantized TFLite (INT8)
- **File**: `plant_disease_mobilenet_quantized.tflite`
- **Size**: ~4-6 MB (70% smaller!)
- **Accuracy**: ~1-2% lower (usually acceptable)
- **Speed**: 2-3x faster inference
- **Use for**: Mobile apps, edge devices, IoT

## Usage Examples

### Python (Desktop/Server)

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path='plant_disease_mobilenet.tflite')
interpreter.allocate_tensors()

# Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Preprocess image
img = load_img('image.jpg', target_size=(224, 224))
x = img_to_array(img) / 255.0
x = np.expand_dims(x, axis=0).astype(np.float32)

# Run inference
interpreter.set_tensor(input_details[0]['index'], x)
interpreter.invoke()
predictions = interpreter.get_tensor(output_details[0]['index'])

# Get result
predicted_class = np.argmax(predictions[0])
confidence = predictions[0][predicted_class]
```

### Android (Kotlin)

```kotlin
// Load model
val interpreter = Interpreter(loadModelFile("plant_disease_mobilenet.tflite"))

// Preprocess image
val inputBuffer = ByteBuffer.allocateDirect(4 * 224 * 224 * 3)
// ... convert bitmap to inputBuffer ...

// Run inference
val outputBuffer = ByteBuffer.allocateDirect(4 * 12) // 12 classes
interpreter.run(inputBuffer, outputBuffer)

// Get result
val predictions = FloatArray(12)
outputBuffer.rewind()
outputBuffer.asFloatBuffer().get(predictions)
val maxIndex = predictions.indices.maxBy { predictions[it] }
```

### iOS (Swift)

```swift
// Load model
let model = try Interpreter(modelPath: "plant_disease_mobilenet.tflite")
try model.allocateTensors()

// Preprocess image
let inputData = Data(...) // Convert UIImage to Data
try model.copy(inputData, toInputAt: 0)

// Run inference
try model.invoke()

// Get result
let outputTensor = try model.output(at: 0)
let predictions = outputTensor.data.toArray(type: Float32.self)
let maxIndex = predictions.enumerated().max(by: { $0.element < $1.element })?.offset
```

## File Sizes Comparison

| Model Type | File Size | Accuracy | Speed |
|------------|-----------|----------|-------|
| Keras (.h5) | ~60 MB | 100% | Baseline |
| TFLite (Float32) | ~15-20 MB | 100% | Similar |
| TFLite (Quantized) | ~4-6 MB | 98-99% | 2-3x faster |

## Deployment Options

### Mobile Apps
1. **Android**: Add `.tflite` file to `app/src/main/assets/`
2. **iOS**: Add `.tflite` file to Xcode project

### Edge Devices
- **Raspberry Pi**: Use TensorFlow Lite Python API
- **Jetson Nano**: Use TensorFlow Lite or TensorRT
- **ESP32**: Use TensorFlow Lite Micro

### Web
- Convert to TensorFlow.js format (separate conversion needed)

## Troubleshooting

### Issue: Model file too large
**Solution**: Use quantized version (`_quantized.tflite`)

### Issue: Predictions differ from Keras model
**Solution**: 
- Check preprocessing matches exactly
- Use standard TFLite (not quantized) if accuracy critical
- Verify input shape is (1, 224, 224, 3)

### Issue: Slow inference on mobile
**Solution**:
- Use quantized model
- Enable GPU delegate (Android)
- Use Core ML (iOS)

## Next Steps

1. ✅ Convert model: `python convert_to_tflite.py`
2. ✅ Test model: `python test_tflite.py`
3. 📱 Integrate into mobile app
4. 🚀 Deploy to production

## Additional Resources

- [TensorFlow Lite Documentation](https://www.tensorflow.org/lite)
- [TensorFlow Lite Android Guide](https://www.tensorflow.org/lite/android)
- [TensorFlow Lite iOS Guide](https://www.tensorflow.org/lite/ios)

