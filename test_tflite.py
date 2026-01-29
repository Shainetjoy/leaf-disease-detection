"""
Test TensorFlow Lite Model
Verify that TFLite model works correctly
"""
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import json
import os
import sys

# Configuration
TFLITE_MODEL_PATH = 'plant_disease_mobilenet.tflite'  # or 'plant_disease_mobilenet_quantized.tflite'
IMAGE_SIZE = 224

def load_tflite_model(model_path):
    """Load TFLite model"""
    if not os.path.exists(model_path):
        print(f"Error: TFLite model '{model_path}' not found!")
        print("Available .tflite files:")
        for file in os.listdir('.'):
            if file.endswith('.tflite'):
                print(f"  - {file}")
        sys.exit(1)
    
    print(f"Loading TFLite model: {model_path}")
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    print("Model loaded successfully!")
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print(f"\nInput details:")
    print(f"  Shape: {input_details[0]['shape']}")
    print(f"  Type: {input_details[0]['dtype']}")
    print(f"Output details:")
    print(f"  Shape: {output_details[0]['shape']}")
    print(f"  Type: {output_details[0]['dtype']}")
    
    return interpreter, input_details, output_details

def preprocess_image(img_path):
    """Preprocess image for TFLite model"""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    
    # Load and resize image
    img = load_img(img_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert to array and normalize
    x = img_to_array(img) / 255.0
    
    # Add batch dimension
    x = np.expand_dims(x, axis=0).astype(np.float32)
    
    return x

def predict_tflite(interpreter, input_details, output_details, img_path, class_names):
    """Make prediction using TFLite model"""
    print(f"\nProcessing image: {img_path}")
    
    # Preprocess image
    x = preprocess_image(img_path)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], x)
    
    # Run inference
    interpreter.invoke()
    
    # Get output
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predictions = output_data[0]
    
    # Get top prediction
    idx = int(np.argmax(predictions))
    conf = float(np.max(predictions))
    predicted_class = class_names[idx]
    
    # Get top 3 predictions
    top_3_indices = np.argsort(predictions)[-3:][::-1]
    top_3 = []
    for i in top_3_indices:
        top_3.append({
            'class': class_names[i],
            'confidence': float(predictions[i]),
            'index': int(i)
        })
    
    return {
        'predicted_class': predicted_class,
        'confidence': conf,
        'class_index': idx,
        'top_3': top_3
    }

def compare_with_keras():
    """Compare TFLite predictions with original Keras model"""
    print("\n" + "="*60)
    print("COMPARING TFLITE vs KERAS MODEL")
    print("="*60)
    
    keras_model_path = 'plant_disease_mobilenet_best.h5'
    if not os.path.exists(keras_model_path):
        print("Keras model not found, skipping comparison")
        return
    
    # Load Keras model
    keras_model = tf.keras.models.load_model(keras_model_path)
    
    # Load TFLite model
    interpreter, input_details, output_details = load_tflite_model(TFLITE_MODEL_PATH)
    
    # Load class names
    with open('class_names.json', 'r') as f:
        class_names = json.load(f)
    
    # Find a test image
    test_image = None
    dataset_dir = "dataset"
    if os.path.exists(dataset_dir):
        for root, dirs, files in os.walk(dataset_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image = os.path.join(root, file)
                    break
            if test_image:
                break
    
    if not test_image:
        print("No test image found")
        return
    
    print(f"\nTest image: {test_image}")
    
    # Keras prediction
    x = preprocess_image(test_image)
    keras_pred = keras_model.predict(x, verbose=0)[0]
    keras_idx = np.argmax(keras_pred)
    keras_conf = keras_pred[keras_idx]
    
    # TFLite prediction
    interpreter.set_tensor(input_details[0]['index'], x)
    interpreter.invoke()
    tflite_pred = interpreter.get_tensor(output_details[0]['index'])[0]
    tflite_idx = np.argmax(tflite_pred)
    tflite_conf = tflite_pred[tflite_idx]
    
    print(f"\nKeras Model:")
    print(f"  Prediction: {class_names[keras_idx]}")
    print(f"  Confidence: {keras_conf*100:.2f}%")
    
    print(f"\nTFLite Model:")
    print(f"  Prediction: {class_names[tflite_idx]}")
    print(f"  Confidence: {tflite_conf*100:.2f}%")
    
    # Compare
    if keras_idx == tflite_idx:
        print("\n✓ Predictions match!")
    else:
        print("\n⚠ Predictions differ!")
    
    diff = np.abs(keras_pred - tflite_pred).max()
    print(f"Max prediction difference: {diff:.6f}")
    
    if diff < 0.01:
        print("✓ Predictions are very similar (good conversion!)")
    else:
        print("⚠ Significant difference detected")

def main():
    """Main function"""
    # Check which model to use
    if len(sys.argv) > 1:
        model_path = sys.argv[1]
    else:
        # Try quantized first, then standard
        if os.path.exists('plant_disease_mobilenet_quantized.tflite'):
            model_path = 'plant_disease_mobilenet_quantized.tflite'
            print("Using quantized model (smaller, faster)")
        else:
            model_path = TFLITE_MODEL_PATH
    
    # Load TFLite model
    interpreter, input_details, output_details = load_tflite_model(model_path)
    
    # Load class names
    try:
        with open('class_names.json', 'r') as f:
            class_names = json.load(f)
    except FileNotFoundError:
        print("Error: class_names.json not found!")
        sys.exit(1)
    
    # Get image path
    if len(sys.argv) > 2:
        image_path = sys.argv[2]
    else:
        print("\nNo image path provided.")
        print("Usage: python test_tflite.py [model_path] [image_path]")
        
        # Try to find an example image
        dataset_dir = "dataset"
        if os.path.exists(dataset_dir):
            for root, dirs, files in os.walk(dataset_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        image_path = os.path.join(root, file)
                        print(f"\nUsing example image: {image_path}")
                        break
                if 'image_path' in locals():
                    break
        else:
            sys.exit(1)
    
    # Make prediction
    try:
        result = predict_tflite(interpreter, input_details, output_details, image_path, class_names)
        
        # Display results
        print("\n" + "="*60)
        print("TFLITE PREDICTION RESULTS")
        print("="*60)
        print(f"Image: {image_path}")
        print(f"\nPredicted Class: {result['predicted_class']}")
        print(f"Confidence: {result['confidence']*100:.2f}%")
        print(f"Class Index: {result['class_index']}")
        
        print("\nTop 3 Predictions:")
        print("-" * 60)
        for i, pred in enumerate(result['top_3'], 1):
            print(f"{i}. {pred['class']:50s} {pred['confidence']*100:6.2f}%")
        
        print("="*60)
        
        # Compare with Keras if available
        compare_with_keras()
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

