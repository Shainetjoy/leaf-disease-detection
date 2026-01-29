import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers
import numpy as np
import json
import os
import sys

# Configuration - MUST match training configuration
MODEL_PATH = 'plant_disease_model.h5'  # or 'plant_disease_model_final.h5'
IMAGE_SIZE = (200, 200)  # Must match training size

def load_model_and_classes():
    """Load the trained model and class names"""
    print("Loading model...")
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file '{MODEL_PATH}' not found!")
        print("Available model files:")
        for file in os.listdir('.'):
            if file.endswith('.h5'):
                print(f"  - {file}")
        sys.exit(1)
    
    model = tf.keras.models.load_model(MODEL_PATH)
    
    # Ensure model is in inference mode
    # This is critical for:
    # 1. BatchNormalization - uses moving averages instead of batch statistics
    # 2. Dropout - disabled during inference
    model.trainable = False
    
    # Explicitly compile to ensure inference mode
    # This ensures Dropout and BatchNormalization behave correctly
    model.compile()
    
    print("Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
    print(f"Model output shape: {model.output_shape}")
    
    # Load class names
    try:
        with open('class_names.json', 'r') as f:
            class_names = json.load(f)
        print(f"Class names loaded: {len(class_names)} classes")
    except FileNotFoundError:
        print("Warning: class_names.json not found. Using default class indices.")
        class_names = None
    
    return model, class_names

def preprocess_image(img_path):
    """
    Preprocess a single image for prediction.
    This MUST match the preprocessing used during training.
    """
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image file not found: {img_path}")
    
    try:
        # Load image and resize to match training size
        # color_mode='rgb' ensures 3 channels (matches training)
        img = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode='rgb')
        
        # Convert to array (shape: (200, 200, 3))
        img_array = image.img_to_array(img)
        
        # Verify shape
        if img_array.shape != (*IMAGE_SIZE, 3):
            raise ValueError(f"Image shape mismatch. Expected {(*IMAGE_SIZE, 3)}, got {img_array.shape}")
        
        # Add batch dimension: (1, 200, 200, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Normalize pixel values to [0, 1] - CRITICAL: Must match training!
        # Training uses: layers.Rescaling(1./255)
        img_array = img_array / 255.0
        
        # Verify normalization
        if img_array.max() > 1.0 or img_array.min() < 0.0:
            raise ValueError(f"Normalization failed. Pixel values should be in [0, 1], got [{img_array.min():.3f}, {img_array.max():.3f}]")
        
        return img_array.astype(np.float32)
        
    except Exception as e:
        raise ValueError(f"Error preprocessing image '{img_path}': {str(e)}")

def predict_image(model, img_path, class_names=None):
    """
    Make prediction on a single image
    """
    print(f"\nProcessing image: {img_path}")
    
    # Preprocess image
    img_array = preprocess_image(img_path)
    
    # Make prediction
    # model.predict() automatically sets training=False for all layers
    # This ensures:
    # - Dropout is disabled (no random dropout)
    # - BatchNormalization uses moving averages (not batch statistics)
    predictions = model.predict(img_array, verbose=0)
    
    # Alternative: Direct call with training=False (faster for single images)
    # predictions = model(img_array, training=False).numpy()
    
    # Get predicted class index
    predicted_class_idx = np.argmax(predictions[0])
    
    # Get confidence score
    confidence = predictions[0][predicted_class_idx]
    
    # Get class name
    if class_names:
        predicted_class = class_names[predicted_class_idx]
    else:
        predicted_class = f"Class {predicted_class_idx}"
    
    # Get top 3 predictions
    top_3_indices = np.argsort(predictions[0])[-3:][::-1]
    top_3_predictions = []
    for idx in top_3_indices:
        if class_names:
            class_name = class_names[idx]
        else:
            class_name = f"Class {idx}"
        top_3_predictions.append({
            'class': class_name,
            'confidence': float(predictions[0][idx]),
            'index': int(idx)
        })
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'class_index': int(predicted_class_idx),
        'top_3': top_3_predictions,
        'all_predictions': predictions[0].tolist()
    }

def diagnose_model(model, class_names):
    """Print diagnostic information about the model"""
    print("\n" + "="*60)
    print("MODEL DIAGNOSTICS")
    print("="*60)
    print(f"Input shape: {model.input_shape}")
    print(f"Output shape: {model.output_shape}")
    
    num_classes = model.output_shape[1] if len(model.output_shape) > 1 else None
    print(f"Number of classes (model): {num_classes}")
    print(f"Class names available: {len(class_names) if class_names else 0}")
    
    # Check for mismatch
    if class_names and num_classes:
        if len(class_names) != num_classes:
            print(f"\n⚠ WARNING: Class count mismatch!")
            print(f"  Model expects: {num_classes} classes")
            print(f"  Class names file has: {len(class_names)} classes")
            print("  This will cause incorrect predictions!")
        else:
            print("✓ Class count matches")
    
    if class_names:
        print("\nClasses:")
        for i, name in enumerate(class_names):
            print(f"  {i}: {name}")
    print("="*60 + "\n")

def main():
    """Main function to run predictions"""
    # Load model and class names
    model, class_names = load_model_and_classes()
    
    # Run diagnostics
    diagnose_model(model, class_names)
    
    # Get image path from command line or use default
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Default: use first image from dataset for testing
        print("No image path provided. Using example image from dataset...")
        dataset_dir = "dataset"
        if os.path.exists(dataset_dir):
            # Find first image
            for root, dirs, files in os.walk(dataset_dir):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        image_path = os.path.join(root, file)
                        break
                if 'image_path' in locals():
                    break
        else:
            print("Error: Please provide an image path as argument")
            print("Usage: python predict_image.py <path_to_image>")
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
        print(f"Error during prediction: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

