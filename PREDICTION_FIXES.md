# Plant Disease Detection - Prediction Issues & Fixes

## Common Issues Causing Poor Predictions

### 1. **Model Not in Inference Mode** ⚠️ CRITICAL
**Problem:** Dropout and BatchNormalization layers behave differently during training vs inference.

**Fix:** The updated scripts now ensure:
- `model.trainable = False`
- `model.compile()` to set inference mode
- `model.predict()` automatically uses `training=False`

### 2. **Image Preprocessing Mismatch** ⚠️ CRITICAL
**Problem:** Images must be preprocessed exactly as during training.

**Training preprocessing:**
- Resize to 200x200 pixels
- Normalize to [0, 1] range (divide by 255)
- RGB color mode (3 channels)

**Fix:** The `predict_image.py` script now matches training exactly.

### 3. **Class Names Mismatch**
**Problem:** Class indices don't match model output.

**Fix:** 
- Verify `class_names.json` has the same number of classes as model output
- Ensure class order matches training order
- Run diagnostics to check: `python predict_image.py`

### 4. **Model File Issues**
**Problem:** Using wrong or corrupted model file.

**Fix:**
- Use `plant_disease_model.h5` (best model from training)
- Or use `plant_disease_model_final.h5` (final epoch model)
- Verify model loads without errors

## Diagnostic Tools

### 1. Test Predictions on Dataset
```bash
python test_prediction.py
```
This tests predictions on actual dataset images and shows accuracy.

### 2. Diagnose Preprocessing
```bash
python diagnose_preprocessing.py
```
This compares training vs prediction preprocessing methods.

### 3. Test Single Image
```bash
python predict_image.py path/to/image.jpg
```
This makes a prediction and shows detailed diagnostics.

## Quick Fix Checklist

- [ ] Model file exists (`plant_disease_model.h5`)
- [ ] Class names file exists (`class_names.json`)
- [ ] Class count matches model output
- [ ] Images are 200x200 pixels
- [ ] Images are normalized to [0, 1]
- [ ] Model is in inference mode
- [ ] Using correct model file

## Expected Behavior

When working correctly:
- Predictions should be consistent across multiple runs
- Accuracy on test images should match validation accuracy from training
- Confidence scores should be reasonable (>0.1 for correct predictions)

## If Issues Persist

1. **Re-train the model** - Model may not have learned properly
2. **Check dataset** - Ensure training data is properly labeled
3. **Verify model architecture** - Check if model is appropriate for the task
4. **Check training logs** - Verify model achieved good validation accuracy

## Updated Files

- `predict_image.py` - Enhanced with better error handling and diagnostics
- `test_prediction.py` - Test predictions on dataset images
- `diagnose_preprocessing.py` - Compare preprocessing methods

