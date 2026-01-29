# MobileNet Transfer Learning for Plant Disease Detection

This is an improved version using MobileNet transfer learning, adapted from the Colab notebook.

## Why MobileNet?

- **Better accuracy**: Pre-trained on ImageNet, learns better features
- **Faster training**: Transfer learning requires fewer epochs
- **More robust**: Handles variations in images better
- **Standard architecture**: 224x224 input size, widely used

## Files Created

1. **`train_mobilenet.py`** - Train the MobileNet model
2. **`predict_mobilenet.py`** - Make predictions on new images
3. **`evaluate_mobilenet.py`** - Evaluate model and generate confusion matrix

## How to Use

### 1. Train the Model

```bash
python train_mobilenet.py
```

This will:
- Load MobileNet pre-trained on ImageNet
- Add custom classifier for your 12 plant disease classes
- Train with data augmentation
- Save best model as `plant_disease_mobilenet_best.h5`
- Generate training history plots

### 2. Make Predictions

```bash
python predict_mobilenet.py path/to/image.jpg
```

Example:
```bash
python predict_mobilenet.py dataset/Potato___Early_blight/Potato___Early_blight1.JPG
```

### 3. Evaluate Model

```bash
python evaluate_mobilenet.py
```

This generates:
- Classification report
- Confusion matrix (saved as PNG)
- Per-class accuracy

## Key Differences from Simple CNN

| Feature | Simple CNN | MobileNet |
|---------|-----------|-----------|
| Architecture | Custom | Pre-trained MobileNet |
| Input Size | 200x200 | 224x224 |
| Training Time | Longer | Shorter (transfer learning) |
| Accuracy | Lower | Higher |
| Data Augmentation | No | Yes |

## Model Architecture

```
Input (224x224x3)
    ↓
MobileNet Base (frozen, pre-trained)
    ↓
Global Average Pooling
    ↓
Dropout (0.2)
    ↓
Dense (12 classes, softmax)
```

## Training Features

- **Data Augmentation**: Rotation, zoom, shift, flip
- **Early Stopping**: Stops if validation loss doesn't improve
- **Model Checkpointing**: Saves best model automatically
- **Learning Rate Reduction**: Adjusts LR when stuck

## Expected Results

With proper training, you should see:
- **Validation Accuracy**: 85-95%+ (much better than simple CNN)
- **Faster convergence**: Good results in 10-15 epochs
- **Better generalization**: Works well on new images

## Troubleshooting

1. **Out of Memory**: Reduce batch size to 16
2. **Slow Training**: Reduce epochs or use GPU
3. **Low Accuracy**: 
   - Check if dataset is balanced
   - Increase training epochs
   - Verify image preprocessing

## Model Files

After training, you'll have:
- `plant_disease_mobilenet_best.h5` - Best model (use this!)
- `plant_disease_mobilenet_final.h5` - Final epoch model
- `training_history.png` - Training curves
- `class_names.json` - Class names (auto-generated)

