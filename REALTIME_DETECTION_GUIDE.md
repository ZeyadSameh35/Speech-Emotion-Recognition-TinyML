# Real-Time Speech Emotion Detection Guide

## Overview

The `realtime_emotion_detector.py` script captures audio from your microphone and predicts emotions in real-time using the trained Speech Emotion Recognition model.

## Requirements

Before running, install the required package:

```bash
pip install pyaudio
```

**Note:** If `pyaudio` installation fails on Windows, download the wheel file:
1. Visit: https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
2. Download the appropriate `.whl` file for your Python version (e.g., `PyAudio‑0.2.11‑cp313‑cp313‑win_amd64.whl` for Python 3.13 64-bit)
3. Install: `pip install path/to/downloaded_file.whl`

## Quick Start

### Basic Usage

```bash
python realtime_emotion_detector.py
```

This will:
- Load the quantized TFLite model (`output/Models/SER_quant.tflite`)
- Start capturing audio from your default microphone
- Display emotion predictions in real-time with color-coded output

### Test Microphone First

```bash
python realtime_emotion_detector.py --test-mic
```

This will show your microphone audio levels before starting emotion detection.

### Use Different Model

```bash
# Use Keras .h5 model
python realtime_emotion_detector.py --model output/Models/Speech-Emotion-Recognition-Model.h5

# Use standard TFLite model
python realtime_emotion_detector.py --model output/Models/SER.tflite
```

### Adjust Analysis Window

```bash
# Analyze every 3 seconds (slower updates but more context)
python realtime_emotion_detector.py --duration 3.0

# Analyze every 1 second (faster updates but less context)
python realtime_emotion_detector.py --duration 1.0
```

## How It Works

1. **Audio Capture**: Continuously captures audio from microphone in chunks
2. **Buffering**: Accumulates audio data for specified duration (default 2 seconds)
3. **Feature Extraction**: Extracts MFCC features from audio buffer
4. **Prediction**: Runs model inference to predict emotion
5. **Display**: Shows real-time results with color-coded emotions and probability bars
6. **Overlap**: Uses 50% overlap between windows for smooth updates

## Output Format

```
[14:23:45] 🎯 Happy (87.3%) | Neu: ░░░░░░░░░░ Hap: ████████░░ Sur: ░░░░░░░░░░ Unp: ░░░░░░░░░░
```

- **Timestamp**: Current time
- **Emotion**: Predicted emotion with color coding
  - 🟢 **Green**: Happy
  - 🟡 **Yellow**: Surprise
  - 🔴 **Red**: Unpleasant
  - ⚪ **White**: Neutral
- **Confidence**: Model confidence percentage
- **Probability Bars**: Visual representation of all emotion probabilities

## Tips for Best Results

### 1. Microphone Setup
- Use a good quality microphone
- Position it 10-30 cm from your mouth
- Minimize background noise
- Test audio levels with `--test-mic` flag

### 2. Speaking
- Speak naturally and clearly
- Express emotions intentionally for testing
- Allow 1-2 seconds for initial prediction
- Model expects continuous speech (not silence)

### 3. Environment
- Quiet room recommended
- Avoid echo or reverb
- Close windows/doors to reduce external noise
- Turn off fans or air conditioning if possible

### 4. Model Selection
- **TFLite Quantized** (`SER_quant.tflite`): Fastest, smallest, recommended
- **TFLite** (`SER.tflite`): Fast, good accuracy
- **Keras H5** (`Speech-Emotion-Recognition-Model.h5`): May have compatibility issues with newer TensorFlow

## Troubleshooting

### PyAudio Installation Failed

**Windows:**
```bash
# Download wheel from https://www.lfd.uci.edu/~gohlke/pythonlibs/#pyaudio
pip install PyAudio-0.2.11-cp313-cp313-win_amd64.whl
```

**Linux (Ubuntu/Debian):**
```bash
sudo apt-get install portaudio19-dev python3-pyaudio
pip install pyaudio
```

**macOS:**
```bash
brew install portaudio
pip install pyaudio
```

### No Microphone Detected

- Check microphone is connected and enabled
- On Windows: Settings → Privacy → Microphone → Allow apps to access
- Test with `--test-mic` flag to verify audio input

### Model Not Found

```bash
# Check available models
ls output/Models/

# Specify correct path
python realtime_emotion_detector.py --model output/Models/SER_quant.tflite
```

### Low Accuracy / Wrong Predictions

- Model was trained on acted emotions from datasets (RAVDESS, TESS, SAVEE)
- Natural speech emotions are more subtle
- Try exaggerating emotions for testing
- Retrain model with your own voice samples for better personalization

### High CPU Usage

- Use TFLite quantized model (fastest)
- Increase `--duration` to reduce inference frequency
- Close other applications

### Audio Delay

- Reduce `--duration` for faster updates (but less context)
- Use TFLite model instead of Keras
- Ensure no other apps are using microphone

## Command-Line Options

```
python realtime_emotion_detector.py [OPTIONS]

Options:
  --model PATH        Path to model file (.tflite or .h5)
                     Default: output/Models/SER_quant.tflite
  
  --test-mic         Test microphone before starting detection
  
  --duration FLOAT   Analysis window duration in seconds
                     Default: 2.0
                     Range: 0.5 - 5.0 seconds
  
  -h, --help         Show help message
```

## Advanced Usage

### Python API

You can import and use the detector in your own Python scripts:

```python
from realtime_emotion_detector import RealtimeEmotionDetector

# Create detector
detector = RealtimeEmotionDetector(
    model_path='output/Models/SER_quant.tflite',
    use_tflite=True
)

# Test microphone
detector.test_microphone()

# Start real-time detection
detector.start()

# Or predict from audio data directly
import numpy as np
audio_data = np.random.randn(32000)  # 2 seconds at 16kHz
emotion, confidence, probs = detector.predict_emotion(audio_data)
print(f"Emotion: {emotion} ({confidence*100:.1f}%)")
```

### Custom Analysis Window

```python
detector = RealtimeEmotionDetector()
detector.RECORD_SECONDS = 3.0  # Analyze every 3 seconds
detector.start()
```

### Save Predictions to File

Modify the `_display_prediction` method to log results:

```python
def _display_prediction(self, emotion, confidence, probs):
    # Log to file
    with open('emotion_log.txt', 'a') as f:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        f.write(f"{timestamp},{emotion},{confidence:.4f}\n")
    
    # Display as normal
    # ... existing display code ...
```

## Performance

### Speed Benchmarks (on typical laptop)

| Model | Inference Time | Real-time Factor |
|-------|----------------|------------------|
| TFLite Quantized | ~10-20ms | 100-200x |
| TFLite | ~15-30ms | 70-130x |
| Keras H5 | ~50-100ms | 20-40x |

**Real-time Factor**: How much faster than real-time audio duration. 100x means processing 1 second of audio takes 10ms.

### Resource Usage

- **CPU**: 5-15% (single core)
- **Memory**: 100-300 MB
- **Disk**: Model files only (150 KB - 1.5 MB)

## Integration Ideas

### 1. Emotion Logger
Log emotions over time for mental health tracking

### 2. Meeting Assistant
Detect emotions during video calls or presentations

### 3. Customer Service
Analyze caller emotions for quality assurance

### 4. Gaming
Use emotion as game input (e.g., voice-controlled emotion-based gameplay)

### 5. Virtual Assistant
Make AI assistants emotion-aware

### 6. Music Recommendation
Suggest music based on detected mood

## Limitations

1. **Training Data**: Model trained on acted emotions, may differ from natural speech
2. **Language**: Trained on English datasets, may not generalize to other languages
3. **Speaker Variability**: Best results with voices similar to training data
4. **Context**: 2-second windows lack conversational context
5. **Background Noise**: Sensitive to noise; works best in quiet environments

## Next Steps

- **Improve Accuracy**: Retrain with your own voice samples
- **Add Features**: Voice activity detection (VAD) to ignore silence
- **Visualization**: Create real-time emotion timeline graph
- **Multi-Speaker**: Detect and separate multiple speakers
- **Export Data**: Log predictions for analysis

## Support

For issues or questions:
1. Check this guide's Troubleshooting section
2. Review `realtime_emotion_detector.py` source code
3. Test with `--test-mic` to verify microphone
4. Try different models with `--model` option

Happy emotion detecting! 🎤😊
