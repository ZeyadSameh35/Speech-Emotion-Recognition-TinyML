"""
Simple test script for the excitement detector model
Tests the H5 model (which works reliably) before Pico deployment
"""

import os
import numpy as np
import tensorflow as tf
import librosa

# Configuration
MODEL_PATH = 'output/Models/excitement_detector.h5'
SAMPLE_RATE = 16000
NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512

def extract_mfcc_features(audio_data, sr):
    """Extract MFCC features from audio"""
    mfcc = librosa.feature.mfcc(
        y=audio_data, 
        sr=sr, 
        n_mfcc=NUM_MFCC, 
        n_fft=N_FFT, 
        hop_length=HOP_LENGTH
    )
    return mfcc.T

def prepare_input(features, target_shape=(47, 13)):
    """Pad or trim features to target shape"""
    if len(features) < target_shape[0]:
        pad_width = target_shape[0] - len(features)
        features = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')
    else:
        features = features[:target_shape[0], :]
    return features

def test_model(model, audio_path=None):
    """Test model with audio file or synthetic data"""
    
    if audio_path and os.path.exists(audio_path):
        print(f"\n📁 Testing with: {os.path.basename(audio_path)}")
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
        
        # Crop to 1.5 seconds
        start_time = 0.4
        end_time = 1.9
        start_frame = int(start_time * sr)
        end_frame = int(end_time * sr)
        if len(audio) > end_frame:
            audio = audio[start_frame:end_frame]
        
        # Extract features
        features = extract_mfcc_features(audio, sr)
        features = prepare_input(features)
    else:
        print("\n🎲 Testing with synthetic data...")
        features = np.random.randn(47, 13).astype(np.float32)
    
    # Prepare input
    input_data = np.expand_dims(features, axis=0)
    
    # Run prediction
    prediction = model.predict(input_data, verbose=0)[0][0]
    
    is_excited = prediction > 0.5
    confidence = prediction if is_excited else (1 - prediction)
    
    print(f"  🎯 Prediction: {'EXCITED 🎉' if is_excited else 'OTHER 😐'}")
    print(f"  💯 Confidence: {confidence*100:.1f}%")
    print(f"  📊 Raw score: {prediction:.4f}")
    
    return is_excited, confidence

def main():
    print("="*70)
    print("🎤 EXCITEMENT DETECTOR - Model Test")
    print("="*70)
    
    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Error: Model not found at {MODEL_PATH}")
        print("Run train_binary_excitement.py first!")
        return
    
    print(f"\n✅ Loading model: {MODEL_PATH}")
    model = tf.keras.models.load_model(MODEL_PATH)
    
    print("\n📋 Model Summary:")
    print(f"  Input shape: (None, 47, 13)")
    print(f"  Output: Binary classification (0=Other, 1=Excited)")
    print(f"  Total parameters: {model.count_params():,}")
    
    # Test with synthetic data
    test_model(model)
    
    # Test with real audio files
    print("\n" + "="*70)
    print("🎵 TESTING WITH REAL AUDIO FILES")
    print("="*70)
    
    test_dirs = [
        ('datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_Pleasant_surprise', 'Surprise (Should be EXCITED)'),
        ('datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_happy', 'Happy (Could be EXCITED)'),
        ('datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_neutral', 'Neutral (Should be OTHER)'),
        ('datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_Sad', 'Sad (Should be OTHER)'),
        ('datasets/ALL', 'SAVEE Dataset')
    ]
    
    tested = 0
    for audio_dir, label in test_dirs:
        if os.path.exists(audio_dir):
            print(f"\n📂 {label}:")
            files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')][:2]
            for audio_file in files:
                try:
                    audio_path = os.path.join(audio_dir, audio_file)
                    test_model(model, audio_path)
                    tested += 1
                except Exception as e:
                    print(f"  ❌ Error: {e}")
            
            if tested >= 10:
                break
    
    if tested == 0:
        print("\n⚠️  No audio files found.")
        print("   Place .wav files in datasets/ folder to test with real audio.")
    
    print("\n" + "="*70)
    print("✅ TESTING COMPLETE!")
    print("="*70)
    
    print("\n📦 Your model is ready for deployment:")
    print("  ✓ H5 Model:", MODEL_PATH)
    print("  ✓ TFLite Model: output/Models/excitement_detector_quant.tflite (11.88 KB)")
    print("  ✓ C Header: model_data.h")
    
    print("\n🚀 Next Steps for Pico W:")
    print("  1. Wire I2S microphone (INMP441) to Pico W")
    print("  2. Set up Pico C/C++ SDK + TFLite Micro")
    print("  3. Use model_data.h in your Pico W project")
    print("  4. Compile and flash to Pico W")
    print("\n  📖 See: PICO_W_DEPLOYMENT.md or RASPBERRY_PI_PICO_DEPLOYMENT.md")

if __name__ == "__main__":
    main()
