# Training the Model for Specific Words - Complete Guide

This guide explains how to adapt the Speech Emotion Recognition model to detect emotions in **specific words** rather than full speech segments.

## Overview

The original model is trained on full speech segments (1.5-2.7 seconds). To detect emotions in specific words, you need to:

1. **Collect word-level audio data** with emotional variations
2. **Modify the preprocessing pipeline** to handle shorter audio segments
3. **Adjust the model architecture** if needed for shorter sequences
4. **Retrain the model** with your word-specific dataset

## Step 1: Data Collection

### Option A: Record Your Own Words

Create a structured dataset of the specific words you want to recognize:

```
data/
├── word1/
│   ├── neutral/
│   │   ├── word1_neutral_001.wav
│   │   ├── word1_neutral_002.wav
│   │   └── ...
│   ├── happy/
│   ├── surprise/
│   └── unpleasant/
├── word2/
│   ├── neutral/
│   ├── happy/
│   └── ...
```

**Recording Guidelines:**
- Use 16kHz or 22.05kHz sampling rate
- Record each word with different emotional expressions
- Minimum 50 samples per word per emotion (more is better)
- Use consistent audio quality and environment
- Include multiple speakers for better generalization
- Keep word duration between 0.3-1.0 seconds

**Tools for Recording:**
- Audacity (free, cross-platform)
- Python: `sounddevice` library
- Your smartphone's voice recorder

### Option B: Extract Words from Existing Datasets

Use the TESS, RAVDESS, or SAVEE datasets and extract specific words:

```python
import librosa
import soundfile as sf

# Example: Extract word from longer utterance
audio, sr = librosa.load('path/to/audio.wav', sr=16000)

# Manual or automatic segmentation
# You'll need to identify start/end times for each word
word_segment = audio[start_sample:end_sample]

# Save extracted word
sf.write('extracted_word.wav', word_segment, sr)
```

## Step 2: Modify the Preprocessing Pipeline

### Key Changes from Original Model

1. **Shorter audio duration**: Words are 0.3-1.0s vs 1.5-2.7s for sentences
2. **Adjusted MFCC frames**: Fewer time frames per sample
3. **Modified cropping**: Don't crop too much from short words

### Updated Preprocessing Code

See the `01b_Word_Level_Training.ipynb` notebook for the complete implementation. Key modifications:

```python
# Original: crops to 1.5s from sentences
start_time = 0.4
end_time = 1.9

# Modified for words: minimal cropping or padding
# For a 0.5-0.8s word, just use the whole duration
WORD_DURATION = 0.8  # Target duration in seconds
signal = librosa.util.fix_length(signal, size=int(WORD_DURATION * sample_rate))
```

## Step 3: Adjust MFCC Feature Extraction

For shorter words, you may get fewer MFCC frames. The model needs consistent input shapes:

```python
# Option 1: Use padding (recommended)
X = tf.keras.preprocessing.sequence.pad_sequences(X, 
                                                   maxlen=TARGET_FRAMES, 
                                                   padding='post',
                                                   dtype='float32')

# Option 2: Use fixed-length audio with zero-padding
TARGET_LENGTH = 16000  # 1 second at 16kHz
signal = librosa.util.fix_length(signal, size=TARGET_LENGTH)
```

## Step 4: Model Architecture Adjustments

For shorter sequences, you might want to reduce the model complexity:

```python
def build_model_for_words(input_shape):
    model = tf.keras.Sequential()
    
    # Smaller LSTM layers for shorter sequences
    model.add(LSTM(64, input_shape=input_shape, return_sequences=True))
    model.add(LSTM(32))
    
    model.add(Dense(32, activation='relu'))
    model.add(Dropout(0.3))
    
    model.add(Dense(4, activation='softmax'))  # 4 emotions
    
    return model
```

## Step 5: Training Process

Follow these steps in the `01b_Word_Level_Training.ipynb` notebook:

1. **Load your word dataset**
2. **Extract MFCC features** with appropriate parameters
3. **Apply data augmentation** (noise, pitch shift, time stretch)
4. **Split data** (train/validation/test)
5. **Train the model** (start with 20-30 epochs)
6. **Evaluate performance** on test set
7. **Convert to TFLite** for deployment

## Step 6: Expected Changes in Performance

### What to Expect:

- **Shorter audio = less context**: Accuracy may be slightly lower (65-75% vs 73%)
- **More variation**: Words have less acoustic information than sentences
- **Speaker dependency**: May need more diverse speakers in training

### Improvement Strategies:

1. **Collect more data**: 100+ samples per word per emotion
2. **Add more augmentation**: Help model generalize better
3. **Try different words**: Some words carry emotion better (e.g., "wow", "no", "yes")
4. **Multi-word training**: Train on multiple words simultaneously
5. **Fine-tuning**: Start with pretrained model and fine-tune on words

## Step 7: Deployment on Arduino

After training, deployment is similar to the original model:

1. Convert to TFLite and quantize
2. Generate C array (`SER_micro.cc`)
3. Upload to Arduino Nano 33 BLE Sense
4. Adjust microphone buffer for word duration

**Note**: For word-level detection, you may want to add:
- Voice Activity Detection (VAD) to detect when speech starts
- Word boundary detection
- Real-time sliding window for continuous detection

## Example: Complete Workflow for Training on "Hello"

```python
# 1. Organize data
# data/hello/neutral/*.wav
# data/hello/happy/*.wav
# data/hello/surprise/*.wav
# data/hello/unpleasant/*.wav

# 2. Load and preprocess
import os
import librosa
import numpy as np

word_dir = "data/hello"
emotions = ['neutral', 'happy', 'surprise', 'unpleasant']
labels = {'neutral': 0, 'happy': 1, 'surprise': 2, 'unpleasant': 3}

data = {'features': [], 'labels': []}

for emotion in emotions:
    emotion_dir = os.path.join(word_dir, emotion)
    for file in os.listdir(emotion_dir):
        if file.endswith('.wav'):
            filepath = os.path.join(emotion_dir, file)
            
            # Load audio
            signal, sr = librosa.load(filepath, sr=16000)
            
            # Pad/trim to fixed length (0.8 seconds)
            signal = librosa.util.fix_length(signal, size=12800)
            
            # Extract MFCC
            mfcc = librosa.feature.mfcc(signal, sr, n_mfcc=13, n_fft=2048, hop_length=512)
            
            # Store
            data['features'].append(mfcc.T)
            data['labels'].append(labels[emotion])

# 3. Train model (see notebook for full code)
# 4. Convert to TFLite
# 5. Deploy to Arduino
```

## Troubleshooting

### Issue: Model accuracy is too low
- **Solution**: Collect more data, ensure emotional variations are clear
- Try different words (some emotions are harder to express in certain words)

### Issue: Different word lengths cause errors
- **Solution**: Use `librosa.util.fix_length()` or padding to standardize

### Issue: Real-time detection misses words
- **Solution**: Implement proper Voice Activity Detection (VAD)
- Adjust Arduino buffer size to match word duration

### Issue: Model overfits quickly
- **Solution**: Add more dropout, use data augmentation, collect diverse speakers

## Next Steps

1. Start with the helper script: `word_data_collector.py`
2. Record or collect your word dataset
3. Run `01b_Word_Level_Training.ipynb` to train
4. Convert and deploy using the existing pipeline

## Resources

- **Existing notebooks**: `01_TFLite_Model_Preparation.ipynb`, `02_Arduino_Nano_Inference.ipynb`
- **Helper script**: `word_data_collector.py`
- **Modified notebook**: `01b_Word_Level_Training.ipynb`

Good luck with your word-level emotion recognition project!
