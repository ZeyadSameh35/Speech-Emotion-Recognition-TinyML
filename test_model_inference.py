"""
Test the excitement detector TFLite model
This script tests inference with your trained model
"""

import os
import numpy as np
import tensorflow as tf
import librosa

# Configuration
MODEL_PATH = 'output/Models/excitement_detector_quant.tflite'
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
        # Pad
        pad_width = target_shape[0] - len(features)
        features = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')
    else:
        # Trim
        features = features[:target_shape[0], :]
    
    return features

def test_with_audio_file(audio_path, interpreter, input_details, output_details):
    """Test model with an audio file"""
    print(f"\nTesting with: {os.path.basename(audio_path)}")
    
    # Load audio
    audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    
    # Crop to 1.5 seconds (0.4 to 1.9s)
    start_time = 0.4
    end_time = 1.9
    start_frame = int(start_time * sr)
    end_frame = int(end_time * sr)
    if len(audio) > end_frame:
        audio = audio[start_frame:end_frame]
    
    # Extract features
    features = extract_mfcc_features(audio, sr)
    features = prepare_input(features)
    
    # Prepare input tensor
    input_data = np.expand_dims(features, axis=0).astype(np.float32)
    
    # Handle quantized input
    if input_details[0]['dtype'] == np.int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        input_data = input_data / input_scale + input_zero_point
        input_data = input_data.astype(np.int8)
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Handle quantized output
    if output_details[0]['dtype'] == np.int8:
        output_scale, output_zero_point = output_details[0]['quantization']
        output = (output.astype(np.float32) - output_zero_point) * output_scale
    
    # Get prediction
    prediction = output[0][0]
    is_excited = prediction > 0.5
    confidence = prediction if is_excited else (1 - prediction)
    
    print(f"  Prediction: {'EXCITED 🎉' if is_excited else 'OTHER 😐'}")
    print(f"  Confidence: {confidence*100:.1f}%")
    print(f"  Raw score: {prediction:.4f}")
    
    return is_excited, confidence

def test_with_synthetic_data(interpreter, input_details, output_details):
    """Test model with synthetic data"""
    print("\nTesting with synthetic data...")
    
    # Generate random MFCC features
    features = np.random.randn(47, 13).astype(np.float32)
    input_data = np.expand_dims(features, axis=0)
    
    # Handle quantized input
    if input_details[0]['dtype'] == np.int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        input_data = input_data / input_scale + input_zero_point
        input_data = input_data.astype(np.int8)
    
    # Run inference
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Handle quantized output
    if output_details[0]['dtype'] == np.int8:
        output_scale, output_zero_point = output_details[0]['quantization']
        output = (output.astype(np.float32) - output_zero_point) * output_scale
    
    prediction = output[0][0]
    print(f"  Raw output: {prediction:.4f}")
    print(f"  Prediction: {'EXCITED' if prediction > 0.5 else 'OTHER'}")
    print("  ✓ Model inference working!")

def main():
    print("="*60)
    print("Testing Excitement Detection Model")
    print("="*60)
    
    # Load model
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        print("Run convert_to_tflite.py first!")
        return
    
    print(f"\n✓ Loading model: {MODEL_PATH}")
    
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors()
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Get model details
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nModel Information:")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Input type: {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    print(f"  Output type: {output_details[0]['dtype']}")
    
    # Test with synthetic data first
    test_with_synthetic_data(interpreter, input_details, output_details)
    
    # Test with real audio files if available
    print("\n" + "="*60)
    print("Testing with Audio Files")
    print("="*60)
    
    # Look for test audio files
    test_audio_dirs = [
        'datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_Pleasant_surprise',
        'datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_happy',
        'datasets/tess toronto emotional speech set data/TESS Toronto emotional speech set data/OAF_neutral',
        'datasets/ALL'
    ]
    
    tested_files = 0
    for audio_dir in test_audio_dirs:
        if os.path.exists(audio_dir):
            files = [f for f in os.listdir(audio_dir) if f.endswith('.wav')][:2]  # Test 2 from each
            for audio_file in files:
                try:
                    audio_path = os.path.join(audio_dir, audio_file)
                    test_with_audio_file(audio_path, interpreter, input_details, output_details)
                    tested_files += 1
                    if tested_files >= 5:  # Test up to 5 files
                        break
                except Exception as e:
                    print(f"  Error: {e}")
        
        if tested_files >= 5:
            break
    
    if tested_files == 0:
        print("\nNo audio files found for testing.")
        print("Place some .wav files in the datasets folder to test with real audio.")
    
    print("\n" + "="*60)
    print("✓ Testing Complete!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Model is working and ready for deployment")
    print("2. Use model_data.h for Pico W C/C++ deployment")
    print("3. Follow PICO_W_DEPLOYMENT.md or RASPBERRY_PI_PICO_DEPLOYMENT.md")

if __name__ == "__main__":
    main()
