"""
Test TFLite Model Script
Test the quantized TFLite model with audio files before deployment

This script allows you to:
1. Test the model with your own audio files
2. Verify model predictions
3. Measure inference time
"""

import os
import sys
import time
import numpy as np
import librosa
import tensorflow as tf

# Configuration
TFLITE_MODEL_PATH = 'output/Models/excitement_detector_quant.tflite'
NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
SAMPLE_RATE = 22050
DOWN_SAMPLE_RATE = 16000

def extract_features(audio_path):
    """
    Extract MFCC features from audio file
    Same preprocessing as training
    """
    print(f"Loading audio: {audio_path}")
    
    # Load audio
    signal, sample_rate = librosa.load(audio_path, sr=SAMPLE_RATE)
    
    # Crop and resample (same as training)
    start_time = 0.4
    end_time = 1.9
    start_frame = int(start_time * sample_rate)
    end_frame = int(end_time * sample_rate)
    
    if len(signal) > end_frame:
        signal = signal[start_frame:end_frame]
    
    signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=DOWN_SAMPLE_RATE)
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=signal, sr=DOWN_SAMPLE_RATE, n_mfcc=NUM_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    features = mfcc.T
    
    # Pad to expected length (47 timesteps based on training)
    if len(features) < 47:
        features = np.pad(features, ((0, 47 - len(features)), (0, 0)), mode='constant')
    else:
        features = features[:47]
    
    return features

def load_tflite_model(model_path):
    """Load and initialize TFLite interpreter"""
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please run 'convert_to_tflite.py' first.")
        sys.exit(1)
    
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    
    return interpreter

def predict(interpreter, features):
    """
    Run inference on features
    
    Returns:
        prediction: float between 0-1
        is_excited: boolean
        confidence: float (percentage)
        inference_time: float (milliseconds)
    """
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    # Prepare input
    input_data = features.reshape(1, 47, 13).astype(np.float32)
    
    # Handle quantized input
    if input_details[0]['dtype'] == np.int8:
        input_scale, input_zero_point = input_details[0]['quantization']
        input_data = input_data / input_scale + input_zero_point
        input_data = input_data.astype(np.int8)
    
    # Set input tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)
    
    # Run inference and measure time
    start_time = time.time()
    interpreter.invoke()
    inference_time = (time.time() - start_time) * 1000  # Convert to ms
    
    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])
    
    # Handle quantized output
    if output_details[0]['dtype'] == np.int8:
        output_scale, output_zero_point = output_details[0]['quantization']
        output = (output.astype(np.float32) - output_zero_point) * output_scale
    
    prediction = output[0][0]
    is_excited = prediction > 0.5
    confidence = (prediction if is_excited else 1 - prediction) * 100
    
    return prediction, is_excited, confidence, inference_time

def test_single_file(interpreter, audio_path):
    """Test model on a single audio file"""
    print("\n" + "="*60)
    print(f"Testing: {audio_path}")
    print("="*60)
    
    try:
        # Extract features
        features = extract_features(audio_path)
        print(f"✓ Features extracted: shape {features.shape}")
        
        # Predict
        prediction, is_excited, confidence, inference_time = predict(interpreter, features)
        
        # Display results
        print("\nResults:")
        print(f"  Raw prediction: {prediction:.4f}")
        print(f"  Classification: {'🎉 EXCITED' if is_excited else '😐 NOT EXCITED'}")
        print(f"  Confidence: {confidence:.1f}%")
        print(f"  Inference time: {inference_time:.2f} ms")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        return False

def test_directory(interpreter, directory_path):
    """Test model on all audio files in a directory"""
    print("\n" + "="*60)
    print(f"Testing all files in: {directory_path}")
    print("="*60)
    
    # Get all audio files
    audio_extensions = ['.wav', '.mp3', '.flac', '.ogg']
    audio_files = []
    
    for root, dirs, files in os.walk(directory_path):
        for file in files:
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(os.path.join(root, file))
    
    if not audio_files:
        print(f"No audio files found in {directory_path}")
        return
    
    print(f"Found {len(audio_files)} audio files\n")
    
    results = []
    
    for i, audio_path in enumerate(audio_files, 1):
        print(f"\n[{i}/{len(audio_files)}] {os.path.basename(audio_path)}")
        
        try:
            features = extract_features(audio_path)
            prediction, is_excited, confidence, inference_time = predict(interpreter, features)
            
            result = {
                'file': os.path.basename(audio_path),
                'prediction': prediction,
                'is_excited': is_excited,
                'confidence': confidence,
                'inference_time': inference_time
            }
            results.append(result)
            
            print(f"  → {'EXCITED' if is_excited else 'NOT EXCITED'} ({confidence:.1f}%) in {inference_time:.2f}ms")
            
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    # Summary
    if results:
        print("\n" + "="*60)
        print("Summary")
        print("="*60)
        
        excited_count = sum(1 for r in results if r['is_excited'])
        avg_inference_time = np.mean([r['inference_time'] for r in results])
        
        print(f"Total files tested: {len(results)}")
        print(f"Detected as EXCITED: {excited_count} ({excited_count/len(results)*100:.1f}%)")
        print(f"Detected as NOT EXCITED: {len(results)-excited_count} ({(len(results)-excited_count)/len(results)*100:.1f}%)")
        print(f"Average inference time: {avg_inference_time:.2f} ms")

def interactive_mode(interpreter):
    """Interactive testing mode"""
    print("\n" + "="*60)
    print("Interactive Testing Mode")
    print("="*60)
    print("Enter audio file path to test, or 'quit' to exit")
    
    while True:
        user_input = input("\nAudio file path: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not os.path.exists(user_input):
            print(f"✗ File not found: {user_input}")
            continue
        
        test_single_file(interpreter, user_input)

def main():
    """Main testing pipeline"""
    print("="*60)
    print("TFLite Model Testing for Excitement Detection")
    print("="*60)
    
    # Load model
    print(f"\nLoading model: {TFLITE_MODEL_PATH}")
    interpreter = load_tflite_model(TFLITE_MODEL_PATH)
    
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    
    print("\nModel Information:")
    print(f"  Input shape: {input_details[0]['shape']}")
    print(f"  Input dtype: {input_details[0]['dtype']}")
    print(f"  Output shape: {output_details[0]['shape']}")
    print(f"  Output dtype: {output_details[0]['dtype']}")
    
    model_size = os.path.getsize(TFLITE_MODEL_PATH) / 1024
    print(f"  Model size: {model_size:.2f} KB")
    
    # Menu
    while True:
        print("\n" + "="*60)
        print("Test Options")
        print("="*60)
        print("1. Test single audio file")
        print("2. Test all files in a directory")
        print("3. Interactive mode")
        print("4. Exit")
        
        choice = input("\nSelect option (1-4): ").strip()
        
        if choice == '1':
            file_path = input("Enter audio file path: ").strip()
            if os.path.exists(file_path):
                test_single_file(interpreter, file_path)
            else:
                print(f"✗ File not found: {file_path}")
        
        elif choice == '2':
            dir_path = input("Enter directory path: ").strip()
            if os.path.exists(dir_path):
                test_directory(interpreter, dir_path)
            else:
                print(f"✗ Directory not found: {dir_path}")
        
        elif choice == '3':
            interactive_mode(interpreter)
        
        elif choice == '4':
            print("\nExiting...")
            break
        
        else:
            print("Invalid option. Please select 1-4.")

if __name__ == "__main__":
    main()
