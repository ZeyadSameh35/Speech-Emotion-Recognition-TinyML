"""
Real-Time Speech Emotion Recognition
Captures audio from microphone and predicts emotions in real-time
"""

import numpy as np
import librosa
import tensorflow as tf
import pyaudio
import wave
import threading
import queue
import time
from pathlib import Path
from datetime import datetime
import sys

class RealtimeEmotionDetector:
    def __init__(self, model_path='output/Models/SER_quant.tflite', use_tflite=True):
        """
        Initialize real-time emotion detector
        
        Args:
            model_path: Path to the model file (.tflite or .h5)
            use_tflite: Whether to use TFLite model (recommended for speed)
        """
        self.model_path = model_path
        self.use_tflite = use_tflite
        
        # Audio parameters
        self.SAMPLE_RATE = 16000
        self.CHUNK_SIZE = 1024  # Audio buffer size
        self.RECORD_SECONDS = 2  # Duration of audio to analyze
        self.CHANNELS = 1
        self.FORMAT = pyaudio.paInt16
        
        # MFCC parameters (must match training)
        self.NUM_MFCC = 13
        self.N_FFT = 2048
        self.HOP_LENGTH = 512
        self.MAX_TIME_STEPS = 47  # Model expects this
        
        # Emotion labels
        self.emotions = ['Neutral', 'Happy', 'Surprise', 'Unpleasant']
        self.emotion_colors = {
            'Neutral': '\033[37m',      # White
            'Happy': '\033[92m',         # Green
            'Surprise': '\033[93m',      # Yellow
            'Unpleasant': '\033[91m'     # Red
        }
        self.RESET_COLOR = '\033[0m'
        
        # Threading
        self.audio_queue = queue.Queue()
        self.running = False
        
        # Load model
        self._load_model()
        
        # PyAudio instance
        self.audio = pyaudio.PyAudio()
        
    def _load_model(self):
        """Load the emotion recognition model"""
        print(f"Loading model from: {self.model_path}")
        
        if self.use_tflite and self.model_path.endswith('.tflite'):
            # Load TFLite model
            self.interpreter = tf.lite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            print(f"✓ TFLite model loaded")
            print(f"  Input shape: {self.input_details[0]['shape']}")
        else:
            # Load Keras model
            try:
                self.model = tf.keras.models.load_model(self.model_path, compile=False)
                self.model.compile(optimizer='adam', 
                                 loss='sparse_categorical_crossentropy',
                                 metrics=['accuracy'])
                print(f"✓ Keras model loaded")
                print(f"  Input shape: {self.model.input_shape}")
            except Exception as e:
                print(f"❌ Error loading Keras model: {e}")
                print("Please provide a .tflite model or check your .h5 model file")
                sys.exit(1)
    
    def extract_features(self, audio_data):
        """
        Extract MFCC features from audio data
        
        Args:
            audio_data: numpy array of audio samples
            
        Returns:
            Padded MFCC features ready for model input
        """
        # Ensure audio is float32
        if audio_data.dtype == np.int16:
            audio_data = audio_data.astype(np.float32) / 32768.0
        
        # Extract MFCC
        mfcc = librosa.feature.mfcc(
            y=audio_data,
            sr=self.SAMPLE_RATE,
            n_mfcc=self.NUM_MFCC,
            n_fft=self.N_FFT,
            hop_length=self.HOP_LENGTH
        )
        
        # Transpose to (time_steps, features)
        features = mfcc.T
        
        # Pad or truncate to expected length
        features_padded = tf.keras.preprocessing.sequence.pad_sequences(
            [features],
            maxlen=self.MAX_TIME_STEPS,
            padding='post',
            truncating='post',
            dtype='float32'
        )
        
        return features_padded
    
    def predict_emotion(self, audio_data):
        """
        Predict emotion from audio data
        
        Args:
            audio_data: numpy array of audio samples
            
        Returns:
            (emotion_name, confidence, all_probabilities)
        """
        # Extract features
        features = self.extract_features(audio_data)
        
        # Predict
        if self.use_tflite:
            self.interpreter.set_tensor(self.input_details[0]['index'], features)
            self.interpreter.invoke()
            predictions = self.interpreter.get_tensor(self.output_details[0]['index'])
        else:
            predictions = self.model.predict(features, verbose=0)
        
        # Get prediction
        predicted_class = np.argmax(predictions[0])
        confidence = predictions[0][predicted_class]
        emotion = self.emotions[predicted_class]
        
        return emotion, confidence, predictions[0]
    
    def audio_callback(self, in_data, frame_count, time_info, status):
        """Callback for audio stream"""
        self.audio_queue.put(in_data)
        return (in_data, pyaudio.paContinue)
    
    def process_audio(self):
        """Process audio from queue and predict emotions"""
        buffer = []
        frames_needed = int(self.SAMPLE_RATE * self.RECORD_SECONDS / self.CHUNK_SIZE)
        
        while self.running:
            try:
                # Get audio data from queue
                data = self.audio_queue.get(timeout=1)
                buffer.append(data)
                
                # When we have enough frames, process them
                if len(buffer) >= frames_needed:
                    # Convert to numpy array
                    audio_data = np.frombuffer(b''.join(buffer), dtype=np.int16)
                    
                    # Predict emotion
                    emotion, confidence, probs = self.predict_emotion(audio_data)
                    
                    # Display results
                    self._display_prediction(emotion, confidence, probs)
                    
                    # Keep only half the buffer (overlap)
                    buffer = buffer[frames_needed // 2:]
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"\n❌ Error processing audio: {e}")
                continue
    
    def _display_prediction(self, emotion, confidence, probs):
        """Display emotion prediction with colors"""
        color = self.emotion_colors.get(emotion, self.RESET_COLOR)
        timestamp = datetime.now().strftime("%H:%M:%S")
        
        # Clear line and print prediction
        sys.stdout.write('\r' + ' ' * 100 + '\r')  # Clear line
        sys.stdout.write(f"[{timestamp}] {color}🎯 {emotion}{self.RESET_COLOR} "
                        f"({confidence*100:.1f}%) | ")
        
        # Show probability bars
        for i, emo in enumerate(self.emotions):
            prob = probs[i]
            bar_length = int(prob * 10)
            bar = '█' * bar_length + '░' * (10 - bar_length)
            emo_color = self.emotion_colors[emo]
            sys.stdout.write(f"{emo_color}{emo[:3]}{self.RESET_COLOR}: {bar} ")
        
        sys.stdout.flush()
    
    def start(self):
        """Start real-time emotion detection"""
        print("\n" + "="*80)
        print("🎤 REAL-TIME SPEECH EMOTION RECOGNITION")
        print("="*80)
        print(f"Sample Rate: {self.SAMPLE_RATE} Hz")
        print(f"Analysis Window: {self.RECORD_SECONDS} seconds")
        print(f"Model: {Path(self.model_path).name}")
        print("\n📊 Emotions: Neutral (White), Happy (Green), Surprise (Yellow), Unpleasant (Red)")
        print("\n🎙️  Starting microphone... Speak naturally!")
        print("Press Ctrl+C to stop\n")
        print("="*80 + "\n")
        
        try:
            # Start audio stream
            self.stream = self.audio.open(
                format=self.FORMAT,
                channels=self.CHANNELS,
                rate=self.SAMPLE_RATE,
                input=True,
                frames_per_buffer=self.CHUNK_SIZE,
                stream_callback=self.audio_callback
            )
            
            # Start processing thread
            self.running = True
            self.process_thread = threading.Thread(target=self.process_audio)
            self.process_thread.start()
            
            # Start stream
            self.stream.start_stream()
            
            # Keep running
            while self.running:
                time.sleep(0.1)
                
        except KeyboardInterrupt:
            print("\n\n⏹️  Stopping...")
            self.stop()
        except Exception as e:
            print(f"\n❌ Error: {e}")
            self.stop()
    
    def stop(self):
        """Stop real-time detection"""
        self.running = False
        
        if hasattr(self, 'stream'):
            self.stream.stop_stream()
            self.stream.close()
        
        self.audio.terminate()
        
        if hasattr(self, 'process_thread'):
            self.process_thread.join()
        
        print("\n✓ Stopped successfully")
        print("="*80 + "\n")
    
    def test_microphone(self):
        """Test microphone and display audio levels"""
        print("\n🎤 Testing microphone...")
        print("Speak into your microphone. Press Ctrl+C to stop.\n")
        
        stream = self.audio.open(
            format=self.FORMAT,
            channels=self.CHANNELS,
            rate=self.SAMPLE_RATE,
            input=True,
            frames_per_buffer=self.CHUNK_SIZE
        )
        
        try:
            while True:
                data = stream.read(self.CHUNK_SIZE)
                audio_data = np.frombuffer(data, dtype=np.int16)
                
                # Calculate volume level
                volume = np.abs(audio_data).mean()
                volume_percent = min(100, (volume / 1000) * 100)
                
                # Display level bar
                bar_length = int(volume_percent / 2)
                bar = '█' * bar_length + '░' * (50 - bar_length)
                
                sys.stdout.write('\r' + ' ' * 100 + '\r')
                sys.stdout.write(f"Volume: {bar} {volume_percent:.1f}%")
                sys.stdout.flush()
                
        except KeyboardInterrupt:
            print("\n✓ Microphone test complete\n")
        finally:
            stream.stop_stream()
            stream.close()


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Real-Time Speech Emotion Recognition')
    parser.add_argument('--model', type=str, default='output/Models/SER_quant.tflite',
                       help='Path to model file (.tflite or .h5)')
    parser.add_argument('--test-mic', action='store_true',
                       help='Test microphone before starting')
    parser.add_argument('--duration', type=float, default=2.0,
                       help='Analysis window duration in seconds')
    
    args = parser.parse_args()
    
    # Check if model exists
    if not Path(args.model).exists():
        print(f"❌ Model file not found: {args.model}")
        print("\nAvailable models:")
        models_dir = Path('output/Models')
        if models_dir.exists():
            for model_file in models_dir.glob('*.tflite'):
                print(f"  - {model_file}")
            for model_file in models_dir.glob('*.h5'):
                print(f"  - {model_file}")
        else:
            print("  No models found in output/Models/")
        sys.exit(1)
    
    # Create detector
    use_tflite = args.model.endswith('.tflite')
    detector = RealtimeEmotionDetector(
        model_path=args.model,
        use_tflite=use_tflite
    )
    detector.RECORD_SECONDS = args.duration
    
    # Test microphone if requested
    if args.test_mic:
        detector.test_microphone()
        
        response = input("Continue with emotion detection? (y/n): ")
        if response.lower() != 'y':
            print("Exiting...")
            sys.exit(0)
    
    # Start detection
    detector.start()


if __name__ == "__main__":
    main()
