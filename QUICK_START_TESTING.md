# Quick Start: Testing the Pre-trained Model

This guide shows you how to use the already trained Speech Emotion Recognition model **without retraining**.

## ✅ Pre-trained Models Available

The project includes these pre-trained models in `output/Models/`:

| Model | Size | Use Case |
|-------|------|----------|
| `Speech-Emotion-Recognition-Model.h5` | 1.5 MB | Original TensorFlow model |
| `SER.tflite` | 515 KB | TensorFlow Lite (mobile/edge) |
| `SER_quant.tflite` | 150 KB | Quantized (fastest, smallest) |
| `SER_micro.cc` | 150 KB | Arduino deployment |

**Emotions detected**: Neutral, Happy, Surprise, Unpleasant

## 🚀 Option 1: Python Script (Easiest)

### Install dependencies (if not already installed)
```powershell
pip install -r requirements.txt
```

### Test with your own audio file
```powershell
# Test with a .wav audio file
python test_pretrained_model.py --audio path\to\your\audio.wav

# Use the original H5 model (slower but full precision)
python test_pretrained_model.py --audio path\to\your\audio.wav --model h5
```

### Test with sample data (demo mode)
```powershell
python test_pretrained_model.py --demo
```

**Note**: Demo mode requires the datasets to be downloaded and processed first.

## 🎯 Option 2: Jupyter Notebook (Interactive)

### Quick Test in Notebook

Create a new cell in any notebook and run:

```python
import numpy as np
import librosa
import tensorflow as tf

# Load the pre-trained model
model = tf.keras.models.load_model('output/Models/Speech-Emotion-Recognition-Model.h5')

# Load and process your audio
audio_path = 'path/to/your/audio.wav'
signal, sr = librosa.load(audio_path, sr=16000)

# Extract MFCC features
mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512)
features = mfcc.T

# Pad to expected shape
features_padded = tf.keras.preprocessing.sequence.pad_sequences(
    [features], maxlen=47, padding='post', dtype='float32'
)

# Predict
predictions = model.predict(features_padded)
predicted_class = np.argmax(predictions[0])

emotions = ['Neutral', 'Happy', 'Surprise', 'Unpleasant']
print(f"Predicted Emotion: {emotions[predicted_class]}")
print(f"Confidence: {predictions[0][predicted_class]*100:.1f}%")

# Show all probabilities
for i, emotion in enumerate(emotions):
    print(f"{emotion}: {predictions[0][i]*100:.1f}%")
```

## 🔧 Option 3: Arduino (Hardware Deployment)

If you have an **Arduino Nano 33 BLE Sense**:

1. Upload the `data_streaming.ino` sketch to your Arduino
2. Open `02_Arduino_Nano_Inference.ipynb`
3. Follow the instructions to run real-time emotion detection

The model runs on-device using the `SER_micro.cc` file!

## 📊 Expected Performance

Based on the pre-trained model:

- **Overall Accuracy**: ~73%
- **Neutral**: 84% (best performance)
- **Happy**: 66%
- **Surprise**: 64%
- **Unpleasant**: 76%

## 🎤 Audio Format Requirements

For best results, your audio should:

- **Format**: WAV file
- **Duration**: 1.5-3.0 seconds
- **Sample Rate**: 16kHz or 22.05kHz (will be resampled)
- **Channels**: Mono (stereo will be converted)
- **Content**: Clear speech with emotion

## 💡 Tips for Better Predictions

1. **Clear audio**: Minimize background noise
2. **Proper duration**: 1.5-2.5 seconds works best
3. **Emotional expression**: Clear emotional tone
4. **Good quality**: Avoid low-quality recordings

## 🔍 Troubleshooting

### Model file not found
```
❌ Model not found: output/Models/Speech-Emotion-Recognition-Model.h5
```
**Solution**: The model files should be in `output/Models/`. If missing, run `01_TFLite_Model_Preparation.ipynb` to train and generate them.

### Import errors
```
Import "tensorflow" could not be resolved
```
**Solution**: Install dependencies:
```powershell
pip install -r requirements.txt
```

### Audio loading errors
```
Error loading audio file
```
**Solution**: Ensure your audio file is in WAV format. Convert if needed:
```python
# Convert MP3 to WAV using librosa
import librosa
import soundfile as sf

audio, sr = librosa.load('audio.mp3', sr=16000)
sf.write('audio.wav', audio, sr)
```

## 📝 Example Outputs

```
Testing: sample_audio.wav
Loading TFLite model: output/Models/SER_quant.tflite
Running inference...

PREDICTION RESULTS
==========================================
Predicted Emotion: Happy
Confidence: 78.3%

All Emotion Probabilities:
  Neutral       12.4% ██████
  Happy         78.3% ███████████████████████████████████████
  Surprise      5.2%  ██
  Unpleasant    4.1%  ██
==========================================
```

## 🎯 Next Steps

- **Test with your own recordings**: Record yourself saying words/sentences with different emotions
- **Fine-tune the model**: Add your own data and retrain for better personalization
- **Deploy to Arduino**: Try real-time emotion detection on hardware
- **Word-level emotions**: Use `01b_Word_Level_Training.ipynb` for specific words

Happy testing! 🎉
