# Quick Start: Binary Excitement Detection for Pico W

This guide helps you train and deploy a lightweight excitement detection model on Raspberry Pi Pico W.

## 📋 Overview

You'll train a **binary classifier** (excited vs not excited) that's optimized for microcontroller deployment.

## 🚀 Steps

### 1. Configure Python Environment

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Data

Your audio files should be organized in the dataset referenced by `output/data_path.csv`. If you need to create this file, run the data preparation notebook first:

```bash
jupyter notebook 01_TFLite_Model_Preparation.ipynb
```

Run cells up to the point where `data_path.csv` is created.

### 3. Train Binary Model

Train the simplified model for excitement detection:

```bash
python train_binary_excitement.py
```

**Expected output:**
- Model saved to: `output/Models/excitement_detector.h5`
- Training plots saved
- ~30KB model size (before quantization)
- Training time: 10-20 minutes

**Note:** The script will look for emotion labeled as `surprise` (code 2) in your dataset and treat it as "excited". All other emotions become "not excited".

### 4. Convert to TFLite

Convert the model to quantized TFLite format for Pico W:

```bash
python convert_to_tflite.py
```

**Expected output:**
- Float32 model: `output/Models/excitement_detector.tflite`
- INT8 quantized model: `output/Models/excitement_detector_quant.tflite`
- Model size: ~15-30KB (quantized)
- Comparison report between original and quantized models

### 5. Test the Model

Test the quantized model before deployment:

```bash
python test_tflite_model.py
```

Options:
1. Test single audio file
2. Test directory of files
3. Interactive mode

### 6. Convert to C Header

For Pico W deployment, convert to C header file:

**Windows (Git Bash/WSL):**
```bash
xxd -i output/Models/excitement_detector_quant.tflite > model_data.h
```

**Or use Python script:**
```bash
python convert_to_header.py
```

### 7. Deploy to Pico W

Follow the complete deployment guide:

```bash
# See detailed instructions in:
PICO_W_DEPLOYMENT.md
```

## 📊 Expected Performance

| Metric | Value |
|--------|-------|
| Model Size | 15-30 KB |
| Training Accuracy | 80-90% |
| Test Accuracy | 75-85% |
| Inference Time (Pico W) | 50-150 ms |
| Memory Usage | ~100 KB |

## 🎯 Key Differences from Multi-Class Model

### Original (Multi-Class)
- 7 emotions (angry, happy, sad, etc.)
- ~1.6M parameters
- ~6 MB model size
- ❌ Too large for Pico W

### Binary (Excitement Detection)
- 2 classes (excited vs not excited)
- ~5K-10K parameters
- ~20 KB model size
- ✅ Fits on Pico W

## 🔧 Customization

### Change Target Emotion

Edit [`train_binary_excitement.py`](train_binary_excitement.py#L77):

```python
# Change this line to detect different emotion:
excitement_emotions = ['surprise', 2]  # Current

# Examples:
# For happiness:
excitement_emotions = ['happy', 1]

# For anger:
excitement_emotions = ['angry', 5]

# For multiple emotions as "excited":
excitement_emotions = ['surprise', 'happy', 2, 1]
```

### Adjust Model Size

Edit [`train_binary_excitement.py`](train_binary_excitement.py#L141):

```python
# Reduce for smaller model:
model = Sequential([
    Conv1D(8, 3, activation='relu', input_shape=input_shape),  # Reduce from 16
    MaxPooling1D(2),
    Flatten(),
    Dense(8, activation='relu'),  # Reduce from 16
    Dense(1, activation='sigmoid')
])

# Increase for better accuracy (if model still fits):
model = Sequential([
    Conv1D(32, 3, activation='relu', input_shape=input_shape),  # Increase to 32
    MaxPooling1D(2),
    Conv1D(32, 3, activation='relu'),
    MaxPooling1D(2),
    Flatten(),
    Dense(32, activation='relu'),
    Dense(1, activation='sigmoid')
])
```

## 🐛 Troubleshooting

### "data_path.csv not found"
**Solution:** Run the data preparation notebook first to create the dataset file.

### "Out of memory" during training
**Solution:** Reduce batch size in `train_binary_excitement.py`:
```python
history = model.fit(..., batch_size=16)  # Reduce from 32
```

### Model too large for Pico W
**Solution:** Reduce model complexity (fewer filters, smaller dense layers).

### Poor accuracy
**Solutions:**
- Collect more training data
- Balance dataset (equal excited/not excited samples)
- Adjust data augmentation parameters
- Train for more epochs

### Quantized model very different from original
**Solution:** Use more representative data samples in `convert_to_tflite.py`:
```python
return X[:200]  # Increase from 100
```

## 📁 File Structure

After running all steps:

```
Speech-Emotion-Recognition-TinyML/
├── train_binary_excitement.py      ← Train binary model
├── convert_to_tflite.py           ← Convert to TFLite
├── test_tflite_model.py           ← Test model
├── PICO_W_DEPLOYMENT.md           ← Deployment guide
├── BINARY_EXCITEMENT_QUICKSTART.md ← This file
├── output/
│   ├── data_path.csv              ← Dataset paths
│   └── Models/
│       ├── excitement_detector.h5              ← Keras model
│       ├── excitement_detector.tflite          ← Float32 TFLite
│       ├── excitement_detector_quant.tflite    ← INT8 TFLite
│       ├── training_history.png
│       └── confusion_matrix.png
└── model_data.h                   ← C header for Pico W
```

## 🎓 Learning Resources

- **Why binary classification?** Simpler problem = smaller model
- **Why Conv1D?** Better than LSTM for small models, captures temporal patterns
- **Why INT8 quantization?** Reduces model size 4x with minimal accuracy loss
- **Why MFCC?** Standard audio features that compress audio information effectively

## 🚦 Next Steps

1. ✅ Train model locally
2. ✅ Verify accuracy with test script
3. ✅ Convert and validate TFLite model
4. 🔜 Deploy to Pico W (see [PICO_W_DEPLOYMENT.md](PICO_W_DEPLOYMENT.md))
5. 🔜 Integrate with your application

## 💡 Tips

- **Start simple:** Get the basic model working before optimizing
- **Test incrementally:** Verify each step (train → convert → test → deploy)
- **Monitor size:** Keep checking model size stays <100KB
- **Balance accuracy vs size:** Bigger model = better accuracy but may not fit

---

**Need help?** Open an issue or check existing documentation!
