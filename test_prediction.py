"""
Test script to verify predictions are working correctly.
This script tests the model on images from the dataset to verify predictions.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers
import numpy as np
import json
import os
from collections import defaultdict

# Configuration - MUST match training
MODEL_PATH = 'plant_disease_model.h5'
DATASET_DIR = "dataset"
IMAGE_SIZE = (200, 200)

def load_model():
    """Load the model"""
    print("Loading model...")
    model = tf.keras.models.load_model(MODEL_PATH)
    model.trainable = False
    model.compile()  # Ensure inference mode
    print("Model loaded!")
    return model

def load_class_names():
    """Load class names"""
    with open('class_names.json', 'r') as f:
        return json.load(f)

def preprocess_image(img_path):
    """Preprocess image exactly as in training"""
    img = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode='rgb')
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array.astype(np.float32)

def test_predictions(model, class_names, num_samples=5):
    """Test predictions on sample images from each class"""
    print("\n" + "="*60)
    print("TESTING PREDICTIONS ON DATASET IMAGES")
    print("="*60)
    
    correct = 0
    total = 0
    results_by_class = defaultdict(lambda: {'correct': 0, 'total': 0})
    
    # Test on images from each class
    for class_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(DATASET_DIR, class_name)
        if not os.path.exists(class_dir):
            print(f"Warning: Class directory not found: {class_dir}")
            continue
        
        # Get image files
        image_files = [f for f in os.listdir(class_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"Warning: No images found in {class_dir}")
            continue
        
        # Test on first few images
        test_files = image_files[:num_samples]
        
        for img_file in test_files:
            img_path = os.path.join(class_dir, img_file)
            try:
                # Preprocess
                img_array = preprocess_image(img_path)
                
                # Predict
                predictions = model.predict(img_array, verbose=0)
                predicted_idx = np.argmax(predictions[0])
                confidence = predictions[0][predicted_idx]
                
                # Check if correct
                is_correct = (predicted_idx == class_idx)
                correct += is_correct
                total += 1
                results_by_class[class_name]['total'] += 1
                if is_correct:
                    results_by_class[class_name]['correct'] += 1
                
                status = "✓" if is_correct else "✗"
                print(f"{status} {class_name:40s} -> {class_names[predicted_idx]:40s} "
                      f"({confidence*100:5.2f}%)")
                
            except Exception as e:
                print(f"✗ Error processing {img_path}: {e}")
                total += 1
                results_by_class[class_name]['total'] += 1
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Overall Accuracy: {correct}/{total} ({correct/total*100:.2f}%)")
    print("\nPer-class accuracy:")
    for class_name in sorted(results_by_class.keys()):
        stats = results_by_class[class_name]
        if stats['total'] > 0:
            acc = stats['correct'] / stats['total'] * 100
            print(f"  {class_name:40s} {stats['correct']}/{stats['total']} ({acc:5.2f}%)")
    print("="*60)
    
    return correct / total if total > 0 else 0

if __name__ == "__main__":
    try:
        model = load_model()
        class_names = load_class_names()
        
        accuracy = test_predictions(model, class_names, num_samples=3)
        
        if accuracy < 0.5:
            print("\n⚠ WARNING: Low accuracy detected!")
            print("Possible issues:")
            print("  1. Model may not be trained properly")
            print("  2. Image preprocessing mismatch")
            print("  3. Model file may be corrupted")
            print("  4. Class names may not match model output")
        elif accuracy >= 0.9:
            print("\n✓ Predictions appear to be working correctly!")
        else:
            print("\n⚠ Moderate accuracy - model may need more training")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

