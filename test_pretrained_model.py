"""
Test Pre-trained Speech Emotion Recognition Model

This script demonstrates how to use the already trained model to predict emotions
from audio files without needing to retrain.

Usage:
    python test_pretrained_model.py --audio path/to/audio.wav
    python test_pretrained_model.py --demo
"""

import os
import argparse
import numpy as np
import librosa
import tensorflow as tf
from pathlib import Path

# Emotion labels
EMOTION_LABELS = {
    0: 'Neutral',
    1: 'Happy',
    2: 'Surprise',
    3: 'Unpleasant'
}

# MFCC parameters (must match training)
NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
SAMPLE_RATE = 16000


def extract_features(audio_path):
    """Extract MFCC features from audio file"""
    print(f"Loading audio: {audio_path}")
    
    # Load audio
    signal, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=sr,
        n_mfcc=NUM_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )
    
    # Transpose to (time_steps, features)
    features = mfcc.T
    
    return features


def predict_emotion_h5(audio_path, model_path='output/Models/Speech-Emotion-Recognition-Model.h5'):
    """Predict emotion using the original H5 model"""
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first using 01_TFLite_Model_Preparation.ipynb")
        return None
    
    print(f"\nLoading model: {model_path}")
    model = tf.keras.models.load_model(model_path)
    
    # Extract features
    features = extract_features(audio_path)
    
    # Pad to expected shape (47 time steps)
    features_padded = tf.keras.preprocessing.sequence.pad_sequences(
        [features],
        maxlen=47,
        padding='post',
        dtype='float32'
    )
    
    # Predict
    print("Running inference...")
    predictions = model.predict(features_padded, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class] * 100
    
    return predicted_class, confidence, predictions[0]


def predict_emotion_tflite(audio_path, model_path='output/Models/SER_quant.tflite'):
    """Predict emotion using the TFLite quantized model (faster, smaller)"""
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found: {model_path}")
        print("Please train the model first using 01_TFLite_Model_Preparation.ipynb")
        return None
    
    print(f"\nLoading TFLite model: {model_path}")
    
    # Load TFLite model
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    # Get input and output details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Extract features
    features = extract_features(audio_path)
    
    # Pad to expected shape (47 time steps)
    features_padded = tf.keras.preprocessing.sequence.pad_sequences(
        [features],
        maxlen=47,
        padding='post',
        dtype='float32'
    )
    
    # Run inference
    print("Running inference...")
    interpreter.set_tensor(input_details[0]['index'], features_padded)
    interpreter.invoke()
    predictions = interpreter.get_tensor(output_details[0]['index'])[0]
    
    predicted_class = np.argmax(predictions)
    confidence = predictions[predicted_class] * 100
    
    return predicted_class, confidence, predictions


def demo_mode():
    """Demo mode - test with sample audio from the datasets if available"""
    print("\n" + "="*60)
    print("DEMO MODE - Testing Pre-trained Model")
    print("="*60)
    
    # Check if we have the data_path.csv file
    csv_path = "output/data_path.csv"
    
    if not os.path.exists(csv_path):
        print("\n❌ No sample data found.")
        print("To test the model, you need to:")
        print("  1. Download RAVDESS, TESS, or SAVEE datasets")
        print("  2. Run 01_TFLite_Model_Preparation.ipynb to prepare data")
        print("  3. Or provide your own audio file:")
        print("     python test_pretrained_model.py --audio your_audio.wav")
        return
    
    import pandas as pd
    
    # Load data paths
    data_df = pd.read_csv(csv_path)
    print(f"\nFound {len(data_df)} audio samples")
    
    # Test with 5 random samples
    num_samples = min(5, len(data_df))
    sample_indices = np.random.choice(len(data_df), num_samples, replace=False)
    
    correct = 0
    total = 0
    
    for idx in sample_indices:
        audio_path = data_df.iloc[idx]['Path']
        true_emotion = data_df.iloc[idx]['Emotions']
        
        if not os.path.exists(audio_path):
            print(f"\n⚠ File not found: {audio_path}")
            continue
        
        print(f"\n{'='*60}")
        print(f"Testing: {Path(audio_path).name}")
        
        # Predict using TFLite model (faster)
        result = predict_emotion_tflite(audio_path)
        
        if result:
            predicted_class, confidence, all_probs = result
            
            print(f"\nTrue Emotion: {EMOTION_LABELS[true_emotion]}")
            print(f"Predicted:    {EMOTION_LABELS[predicted_class]} ({confidence:.1f}% confidence)")
            
            # Show all probabilities
            print("\nAll Predictions:")
            for label_id, prob in enumerate(all_probs):
                bar = '█' * int(prob * 50)
                print(f"  {EMOTION_LABELS[label_id]:12} {prob*100:5.1f}% {bar}")
            
            if predicted_class == true_emotion:
                print("✓ Correct!")
                correct += 1
            else:
                print("✗ Incorrect")
            
            total += 1
    
    if total > 0:
        print(f"\n{'='*60}")
        print(f"Accuracy: {correct}/{total} ({correct/total*100:.1f}%)")
        print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Test pre-trained Speech Emotion Recognition model"
    )
    
    parser.add_argument(
        '--audio',
        type=str,
        help='Path to audio file (.wav) to test'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        choices=['h5', 'tflite'],
        default='tflite',
        help='Model format to use (default: tflite - faster)'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run demo mode with sample data'
    )
    
    args = parser.parse_args()
    
    # Demo mode
    if args.demo:
        demo_mode()
        return
    
    # Test with provided audio
    if args.audio:
        if not os.path.exists(args.audio):
            print(f"❌ Audio file not found: {args.audio}")
            return
        
        print("\n" + "="*60)
        print("TESTING PRE-TRAINED MODEL")
        print("="*60)
        
        # Choose model
        if args.model == 'h5':
            result = predict_emotion_h5(args.audio)
        else:
            result = predict_emotion_tflite(args.audio)
        
        if result:
            predicted_class, confidence, all_probs = result
            
            print("\n" + "="*60)
            print("PREDICTION RESULTS")
            print("="*60)
            print(f"\nPredicted Emotion: {EMOTION_LABELS[predicted_class]}")
            print(f"Confidence: {confidence:.1f}%")
            
            print("\nAll Emotion Probabilities:")
            for label_id, prob in enumerate(all_probs):
                bar = '█' * int(prob * 50)
                print(f"  {EMOTION_LABELS[label_id]:12} {prob*100:5.1f}% {bar}")
            
            print("\n" + "="*60)
    
    else:
        parser.print_help()
        print("\n📝 Examples:")
        print("  # Test with your audio file")
        print("  python test_pretrained_model.py --audio my_audio.wav")
        print("\n  # Test with sample data (demo)")
        print("  python test_pretrained_model.py --demo")
        print("\n  # Use H5 model instead of TFLite")
        print("  python test_pretrained_model.py --audio my_audio.wav --model h5")


if __name__ == "__main__":
    main()
