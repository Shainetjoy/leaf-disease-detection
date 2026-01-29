"""
Predict Plant Disease using MobileNet Model
"""
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
import json
import os
import sys

# Configuration
MODEL_PATH = 'plant_disease_mobilenet_best.h5'  # or 'plant_disease_mobilenet_final.h5'
IMAGE_SIZE = 224

def load_model_and_classes():
    """Load model and class names"""
    print("Loading model...")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Available model files:")
        for file in os.listdir('.'):
            if file.endswith('.h5'):
                print(f"  - {file}")
        sys.exit(1)
    
    model = tf.keras.models.load_model(MODEL_PATH)
    model.trainable = False
    model.compile()
    
    print("Model loaded successfully!")
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    
    # Load class names
    try:
        with open('class_names.json', 'r') as f:
            class_names = json.load(f)
        print(f"Class names loaded: {len(class_names)} classes")
    except FileNotFoundError:
        print("Error: class_names.json not found!")
        sys.exit(1)
    
    return model, class_names

def preprocess_image(img_path):
    """Preprocess image for prediction"""
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    
    # Load and resize image
    img = load_img(img_path, target_size=(IMAGE_SIZE, IMAGE_SIZE))
    
    # Convert to array and normalize
    x = img_to_array(img) / 255.0
    
    # Add batch dimension
    x = np.expand_dims(x, axis=0)
    
    return x

def predict_image(model, img_path, class_names):
    """Make prediction on image"""
    print(f"\nProcessing image: {img_path}")
    
    # Preprocess
    x = preprocess_image(img_path)
    
    # Predict
    pred = model.predict(x, verbose=0)
    
    # Get top prediction
    idx = int(np.argmax(pred))
    conf = float(np.max(pred))
    predicted_class = class_names[idx]
    
    # Get top 3 predictions
    top_3_indices = np.argsort(pred[0])[-3:][::-1]
    top_3 = []
    for i in top_3_indices:
        top_3.append({
            'class': class_names[i],
            'confidence': float(pred[0][i]),
            'index': int(i)
        })
    
    return {
        'predicted_class': predicted_class,
        'confidence': conf,
        'class_index': idx,
        'top_3': top_3
    }

def main():
    """Main function"""
    # Load model and classes
    model, class_names = load_model_and_classes()
    
    # Get image path
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        print("No image path provided.")
        print("Usage: python predict_mobilenet.py <path_to_image>")
        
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
        result = predict_image(model, image_path, class_names)
        
        # Display results
        print("\n" + "="*60)
        print("PREDICTION RESULTS")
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
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

