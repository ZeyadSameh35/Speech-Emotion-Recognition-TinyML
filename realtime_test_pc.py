"""
Real-time Excitement Detection using PC Microphone
Captures audio from your microphone and runs emotion detection in real-time
"""

import os
import numpy as np
import tensorflow as tf
import librosa
import sounddevice as sd
import queue
import threading
import time
from collections import deque

# Configuration
MODEL_PATH = 'output/Models/excitement_detector.h5'
SAMPLE_RATE = 16000
DURATION = 1.5  # seconds of audio to analyze
NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
BUFFER_SIZE = int(SAMPLE_RATE * DURATION)

# Global variables
audio_queue = queue.Queue()
is_running = True
recent_predictions = deque(maxlen=5)  # Store last 5 predictions for smoothing

def extract_mfcc_features(audio_data, sr):
    """Extract MFCC features from audio"""
    try:
        mfcc = librosa.feature.mfcc(
            y=audio_data, 
            sr=sr, 
            n_mfcc=NUM_MFCC, 
            n_fft=N_FFT, 
            hop_length=HOP_LENGTH
        )
        return mfcc.T
    except Exception as e:
        print(f"Error extracting features: {e}")
        return None

def prepare_input(features, target_shape=(47, 13)):
    """Pad or trim features to target shape"""
    if len(features) < target_shape[0]:
        pad_width = target_shape[0] - len(features)
        features = np.pad(features, ((0, pad_width), (0, 0)), mode='constant')
    else:
        features = features[:target_shape[0], :]
    return features

def audio_callback(indata, frames, time_info, status):
    """Callback for audio stream"""
    if status:
        print(f"Audio status: {status}")
    
    # Add audio to queue
    audio_queue.put(indata.copy().flatten())

def process_audio(model):
    """Process audio from queue and run inference"""
    audio_buffer = np.array([])
    
    print("\n🎤 Listening... (Press Ctrl+C to stop)")
    print("="*70)
    
    while is_running:
        try:
            # Get audio chunk from queue
            if not audio_queue.empty():
                chunk = audio_queue.get()
                audio_buffer = np.concatenate([audio_buffer, chunk])
                
                # Process when we have enough audio
                if len(audio_buffer) >= BUFFER_SIZE:
                    # Take the required amount
                    audio_segment = audio_buffer[:BUFFER_SIZE]
                    audio_buffer = audio_buffer[BUFFER_SIZE//2:]  # 50% overlap
                    
                    # Extract features
                    features = extract_mfcc_features(audio_segment, SAMPLE_RATE)
                    
                    if features is not None:
                        features = prepare_input(features)
                        input_data = np.expand_dims(features, axis=0)
                        
                        # Run prediction
                        prediction = model.predict(input_data, verbose=0)[0][0]
                        
                        # Smooth predictions
                        recent_predictions.append(prediction)
                        smoothed_prediction = np.mean(recent_predictions)
                        
                        is_excited = smoothed_prediction > 0.5
                        confidence = smoothed_prediction if is_excited else (1 - smoothed_prediction)
                        
                        # Calculate audio level
                        audio_level = np.abs(audio_segment).mean()
                        
                        # Only show prediction if there's actual audio
                        if audio_level > 0.01:  # Threshold for silence
                            emotion = "EXCITED 🎉" if is_excited else "OTHER 😐"
                            bar_length = int(confidence * 40)
                            bar = "█" * bar_length + "░" * (40 - bar_length)
                            
                            print(f"\r{emotion} │{bar}│ {confidence*100:5.1f}%  ", end="", flush=True)
            else:
                time.sleep(0.01)
                
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError processing audio: {e}")
            time.sleep(0.1)

def main():
    global is_running
    
    print("="*70)
    print("🎤 REAL-TIME EXCITEMENT DETECTOR")
    print("="*70)
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"\n❌ Error: Model not found at {MODEL_PATH}")
        print("Run train_binary_excitement.py first!")
        return
    
    print(f"\n✅ Loading model: {MODEL_PATH}")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # List available audio devices
    print("\n📱 Available audio devices:")
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        if device['max_input_channels'] > 0:
            print(f"  [{i}] {device['name']}")
    
    # Get default input device
    default_device = sd.query_devices(kind='input')
    print(f"\n🎙️  Using: {default_device['name']}")
    
    print("\n💡 Tips:")
    print("  - Speak clearly into your microphone")
    print("  - Try different emotions: excited/surprised vs calm/neutral")
    print("  - The bar shows confidence level")
    print("  - Press Ctrl+C to stop")
    
    input("\nPress Enter to start listening...")
    
    try:
        # Start audio stream
        with sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            callback=audio_callback,
            blocksize=int(SAMPLE_RATE * 0.1)  # 100ms chunks
        ):
            # Start processing in separate thread
            process_thread = threading.Thread(target=process_audio, args=(model,))
            process_thread.start()
            
            # Wait for user to stop
            process_thread.join()
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopping...")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nTroubleshooting:")
        print("  - Make sure your microphone is connected")
        print("  - Check microphone permissions")
        print("  - Try: pip install sounddevice")
    finally:
        is_running = False
    
    print("\n" + "="*70)
    print("✅ Session complete!")
    print("="*70)

if __name__ == "__main__":
    main()
