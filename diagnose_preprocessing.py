"""
Diagnostic script to compare image preprocessing between training and prediction.
This helps identify mismatches that cause poor predictions.
"""
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from tensorflow.keras import layers
import numpy as np
import os

IMAGE_SIZE = (200, 200)
DATASET_DIR = "dataset"

def load_image_training_way(img_path):
    """Load image exactly as done during training"""
    # Training uses image_dataset_from_directory
    # Let's simulate what it does
    img = tf.io.read_file(img_path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMAGE_SIZE)
    img = tf.cast(img, tf.float32)
    # Apply normalization layer (Rescaling(1./255))
    img = img / 255.0
    return img.numpy()

def load_image_prediction_way(img_path):
    """Load image as done in prediction script"""
    img = image.load_img(img_path, target_size=IMAGE_SIZE, color_mode='rgb')
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    return img_array

def compare_preprocessing():
    """Compare preprocessing methods"""
    print("="*60)
    print("PREPROCESSING COMPARISON")
    print("="*60)
    
    # Find a test image
    test_image = None
    for root, dirs, files in os.walk(DATASET_DIR):
        for file in files:
            if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                test_image = os.path.join(root, file)
                break
        if test_image:
            break
    
    if not test_image:
        print("Error: No test image found in dataset")
        return
    
    print(f"\nTest image: {test_image}")
    
    try:
        # Load both ways
        img_training = load_image_training_way(test_image)
        img_prediction = load_image_prediction_way(test_image)
        
        print(f"\nTraining method shape: {img_training.shape}")
        print(f"Prediction method shape: {img_prediction.shape}")
        
        print(f"\nTraining method stats:")
        print(f"  Min: {img_training.min():.6f}, Max: {img_training.max():.6f}")
        print(f"  Mean: {img_training.mean():.6f}, Std: {img_training.std():.6f}")
        print(f"  Dtype: {img_training.dtype}")
        
        print(f"\nPrediction method stats:")
        print(f"  Min: {img_prediction.min():.6f}, Max: {img_prediction.max():.6f}")
        print(f"  Mean: {img_prediction.mean():.6f}, Std: {img_prediction.std():.6f}")
        print(f"  Dtype: {img_prediction.dtype}")
        
        # Compare
        diff = np.abs(img_training - img_prediction)
        max_diff = diff.max()
        mean_diff = diff.mean()
        
        print(f"\nDifference:")
        print(f"  Max difference: {max_diff:.6f}")
        print(f"  Mean difference: {mean_diff:.6f}")
        
        if max_diff < 0.01:
            print("\n✓ Preprocessing methods match closely!")
        else:
            print("\n⚠ WARNING: Significant difference detected!")
            print("This could cause prediction issues.")
            print("\nPossible causes:")
            print("  1. Different image decoding methods")
            print("  2. Different resizing algorithms")
            print("  3. Color space conversion differences")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

def test_model_prediction_consistency():
    """Test if model gives consistent predictions"""
    print("\n" + "="*60)
    print("MODEL PREDICTION CONSISTENCY TEST")
    print("="*60)
    
    try:
        model = tf.keras.models.load_model('plant_disease_model.h5')
        model.trainable = False
        model.compile()
        
        # Find test image
        test_image = None
        for root, dirs, files in os.walk(DATASET_DIR):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    test_image = os.path.join(root, file)
                    break
            if test_image:
                break
        
        if not test_image:
            print("Error: No test image found")
            return
        
        # Load image
        img = load_image_prediction_way(test_image)
        img_batch = np.expand_dims(img, axis=0)
        
        # Predict multiple times
        predictions = []
        for i in range(5):
            pred = model.predict(img_batch, verbose=0)
            predictions.append(pred[0])
        
        # Check consistency
        predictions = np.array(predictions)
        std = predictions.std(axis=0)
        max_std = std.max()
        
        print(f"\nPrediction consistency (5 runs):")
        print(f"  Max std across predictions: {max_std:.6f}")
        
        if max_std < 0.001:
            print("✓ Predictions are consistent (model in inference mode)")
        else:
            print("⚠ WARNING: Predictions vary between runs!")
            print("This suggests the model is not in proper inference mode.")
            print("Possible causes:")
            print("  1. Dropout is still active")
            print("  2. BatchNormalization using batch stats instead of moving averages")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    compare_preprocessing()
    test_model_prediction_consistency()

