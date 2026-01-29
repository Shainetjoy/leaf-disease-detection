# Plant Disease Detection using Deep Learning

A deep learning project for detecting plant diseases from leaf images using Convolutional Neural Networks (CNN) and MobileNet transfer learning.

## 🌿 Features

- **Multiple Model Architectures**: 
  - Simple CNN model
  - MobileNet transfer learning (better accuracy)
- **TensorFlow Lite Support**: Convert models for mobile deployment
- **Comprehensive Evaluation**: Confusion matrix, classification reports, per-class accuracy
- **Easy Prediction**: Simple scripts to predict diseases from images
- **Data Augmentation**: Improves model generalization

## 📋 Dataset

The project uses a dataset with 12 plant disease classes:
- Corn (Cercospora leaf spot, Common rust, Healthy)
- Grape (Black rot, Esca, Healthy)
- Potato (Early blight, Late blight, Healthy)
- Tomato (Early blight, Late blight, Healthy)

## 🚀 Quick Start

### Prerequisites

```bash
pip install tensorflow numpy matplotlib scikit-learn seaborn pillow
```

### Training Models

#### 1. Train Simple CNN Model
```bash
python train_model.py
```

#### 2. Train MobileNet Model (Recommended)
```bash
python train_mobilenet.py
```

### Making Predictions

#### Using Simple CNN
```bash
python predict_image.py path/to/image.jpg
```

#### Using MobileNet
```bash
python predict_mobilenet.py path/to/image.jpg
```

### Evaluating Models

```bash
# Evaluate simple CNN
python evaluate_model.py

# Evaluate MobileNet
python evaluate_mobilenet.py
```

### Converting to TensorFlow Lite

```bash
# Convert model to TFLite
python convert_to_tflite.py

# Test TFLite model
python test_tflite.py
```

## 📁 Project Structure

```
.
├── dataset/                          # Training dataset
│   ├── Corn_(maize)___.../
│   ├── Grape___.../
│   ├── Potato___.../
│   └── Tomato___.../
├── train_model.py                    # Simple CNN training
├── train_mobilenet.py                # MobileNet training (recommended)
├── predict_image.py                  # CNN prediction
├── predict_mobilenet.py              # MobileNet prediction
├── evaluate_model.py                 # CNN evaluation
├── evaluate_mobilenet.py             # MobileNet evaluation
├── convert_to_tflite.py              # TFLite conversion
├── test_tflite.py                    # TFLite testing
├── class_names.json                  # Class labels
└── README.md                         # This file
```

## 🎯 Model Performance

### MobileNet Model
- **Input Size**: 224x224 pixels
- **Architecture**: MobileNet (pre-trained on ImageNet) + Custom classifier
- **Expected Accuracy**: 85-95%+ on validation set
- **Training Time**: ~15-30 minutes (depending on hardware)

### Simple CNN Model
- **Input Size**: 200x200 pixels
- **Architecture**: Custom 5-layer CNN
- **Expected Accuracy**: 70-85% on validation set

## 📱 Mobile Deployment

The project includes TensorFlow Lite conversion for mobile deployment:

1. **Convert model**: `python convert_to_tflite.py`
2. **Two versions created**:
   - Standard TFLite (~15-20 MB)
   - Quantized TFLite (~4-6 MB, faster, slightly less accurate)

See `TFLITE_README.md` for detailed mobile deployment guide.

## 🔧 Configuration

### Image Preprocessing
- Images are resized to match model input size
- Pixel values normalized to [0, 1] range
- RGB color mode (3 channels)

### Training Parameters
- **Batch Size**: 32
- **Epochs**: 20-25
- **Validation Split**: 20%
- **Optimizer**: Adam
- **Loss**: Categorical Crossentropy

## 📊 Output Files

After training, you'll get:
- `plant_disease_model.h5` - Best CNN model
- `plant_disease_mobilenet_best.h5` - Best MobileNet model
- `class_names.json` - Class labels
- `training_history.png` - Training curves
- `confusion_matrix*.png` - Confusion matrices

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is open source and available for educational purposes.

## 🙏 Acknowledgments

- Dataset: Plant Disease Detection Dataset
- TensorFlow/Keras for deep learning framework
- MobileNet architecture for transfer learning

## 📧 Contact

For questions or issues, please open an issue on GitHub.

---

**Note**: Model files (`.h5`, `.tflite`) are excluded from git due to size. Train your own models using the provided scripts.

