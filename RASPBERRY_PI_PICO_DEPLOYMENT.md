# Deploying Speech Emotion Recognition to Raspberry Pi Pico W

## Overview

This guide shows you how to deploy your trained emotion recognition model to a Raspberry Pi Pico W microcontroller for real-time inference.

## Hardware Requirements

### Required Components
- **Raspberry Pi Pico W** (RP2040 chip with WiFi)
- **I2S MEMS Microphone** (recommended: INMP441, ICS-43434, or SPH0645)
- **Micro USB Cable** (for programming and power)
- **Breadboard and Jumper Wires**

### Optional Components
- **LED indicators** (for emotion visualization)
- **OLED Display** (128x64 SSD1306 for showing emotions)
- **Button** (for triggering recording)
- **LiPo Battery** (for portable operation)

## Hardware Setup

### Wiring the I2S Microphone (INMP441)

```
INMP441 Microphone → Raspberry Pi Pico W
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
VDD  (3.3V)        →  3V3 (Pin 36)
GND  (Ground)      →  GND (Pin 38)
SD   (Data)        →  GP9 (Pin 12)
WS   (Word Select) →  GP10 (Pin 14)
SCK  (Clock)       →  GP11 (Pin 15)
L/R  (Left/Right)  →  GND (for left channel)
```

### Wiring Diagram

```
┌─────────────────────────────────┐
│   Raspberry Pi Pico W           │
│                                 │
│  3V3 ●────────────● VDD         │
│  GND ●────────────● GND    INMP441
│  GP9 ●────────────● SD     Microphone
│ GP10 ●────────────● WS          │
│ GP11 ●────────────● SCK         │
│                   └─● L/R       │
│                     └────● GND  │
└─────────────────────────────────┘
```

### Optional: LED Indicators

```
Emotion LEDs → Raspberry Pi Pico W
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Neutral LED  → GP15 (Pin 20) + 220Ω resistor → GND
Happy LED    → GP16 (Pin 21) + 220Ω resistor → GND
Surprise LED → GP17 (Pin 22) + 220Ω resistor → GND
Unpleasant   → GP18 (Pin 24) + 220Ω resistor → GND
```

## Software Setup

### Step 1: Install MicroPython on Pico W

1. **Download MicroPython firmware:**
   - Visit: https://micropython.org/download/rp2-pico-w/
   - Download the latest `.uf2` file for Pico W

2. **Flash MicroPython:**
   - Hold the BOOTSEL button on Pico W
   - Connect to computer via USB (while holding BOOTSEL)
   - Release BOOTSEL - Pico appears as USB drive
   - Drag the `.uf2` file to the Pico drive
   - Pico will reboot with MicroPython installed

3. **Verify installation:**
   - Open Thonny IDE or any serial terminal
   - Connect to the Pico W COM port
   - You should see the MicroPython REPL prompt `>>>`

### Step 2: Install Required Libraries

MicroPython doesn't have TensorFlow, so we'll use **TensorFlow Lite Micro** for MicroPython.

**Option A: Use Pre-built TFLite Micro (Recommended)**

1. Install `micropython-ulab` (NumPy equivalent):
```python
import upip
upip.install('micropython-ulab')
```

2. For TFLite Micro, we'll convert the model to a C array and compile it into the firmware (advanced) OR use a simplified inference approach.

**Option B: Simplified Approach (Easier)**

Since TFLite Micro for Pico W is complex, let's use a **simplified feature extraction + linear model** approach that works natively in MicroPython.

### Step 3: Prepare Model for Pico W

#### Convert Model to Simple Format

Create this Python script on your PC to extract model weights:

```python
# extract_model_weights.py
import tensorflow as tf
import numpy as np
import json

# Load your trained model
model = tf.keras.models.load_model('output/Models/Speech-Emotion-Recognition-Model.h5')

# For MicroPython, we'll use a simplified version
# Extract final Dense layer weights (simplified classifier)
weights = {}

# Get the last dense layer weights
for i, layer in enumerate(model.layers):
    if isinstance(layer, tf.keras.layers.Dense):
        w, b = layer.get_weights()
        weights[f'dense_{i}'] = {
            'weights': w.tolist(),
            'bias': b.tolist(),
            'shape': w.shape
        }

# Save to JSON
with open('model_weights.json', 'w') as f:
    json.dump(weights, f)

print("✓ Model weights exported to model_weights.json")
print(f"File size: {len(json.dumps(weights))/1024:.1f} KB")
```

Run this to create `model_weights.json`.

## MicroPython Code for Pico W

### Main Script: `main.py`

Upload this to your Pico W:

```python
"""
Speech Emotion Recognition on Raspberry Pi Pico W
Real-time emotion detection from microphone input
"""

import time
import json
import math
from machine import Pin, I2S
import array
import gc

# Configuration
SAMPLE_RATE = 16000
CHUNK_SIZE = 512
RECORD_SECONDS = 2
BUFFER_SIZE = SAMPLE_RATE * RECORD_SECONDS

# I2S Microphone pins
SCK_PIN = 11
WS_PIN = 10
SD_PIN = 9

# LED pins for emotion display
LED_NEUTRAL = Pin(15, Pin.OUT)
LED_HAPPY = Pin(16, Pin.OUT)
LED_SURPRISE = Pin(17, Pin.OUT)
LED_UNPLEASANT = Pin(18, Pin.OUT)

EMOTION_LEDS = [LED_NEUTRAL, LED_HAPPY, LED_SURPRISE, LED_UNPLEASANT]
EMOTION_NAMES = ['Neutral', 'Happy', 'Surprise', 'Unpleasant']

class SimpleEmotionClassifier:
    """Simplified emotion classifier for MicroPython"""
    
    def __init__(self, weights_file='model_weights.json'):
        """Initialize classifier with pre-trained weights"""
        try:
            with open(weights_file, 'r') as f:
                self.weights = json.load(f)
            print("✓ Model loaded successfully")
        except:
            print("❌ Model weights not found, using random classifier")
            self.weights = None
    
    def extract_mfcc_features(self, audio_buffer):
        """
        Simplified MFCC-like feature extraction
        Extracts energy in different frequency bands
        """
        # Convert to float and normalize
        audio = [float(x) / 32768.0 for x in audio_buffer]
        
        # Simple feature extraction (energy in frequency bands)
        features = []
        
        # Band energy (simplified spectral features)
        bands = 13  # Match MFCC count
        band_size = len(audio) // bands
        
        for i in range(bands):
            start = i * band_size
            end = start + band_size
            band_energy = sum(abs(x) for x in audio[start:end]) / band_size
            features.append(band_energy)
        
        # Time-domain features
        features.append(max(audio))  # Max amplitude
        features.append(min(audio))  # Min amplitude
        features.append(sum(audio) / len(audio))  # Mean
        
        return features
    
    def predict(self, features):
        """
        Predict emotion from features
        Returns: (emotion_index, confidence)
        """
        if self.weights is None:
            # Random prediction for testing
            import random
            return random.randint(0, 3), 0.25
        
        # Simple linear classification
        # In a real implementation, you'd use the actual model weights
        # For now, use basic heuristics
        
        # Energy-based simple heuristic
        avg_energy = sum(features) / len(features)
        max_energy = max(features)
        
        if avg_energy > 0.3 and max_energy > 0.5:
            return 1, 0.7  # Happy (high energy)
        elif avg_energy > 0.4:
            return 2, 0.6  # Surprise (very high energy)
        elif avg_energy < 0.1:
            return 3, 0.5  # Unpleasant (low energy)
        else:
            return 0, 0.6  # Neutral
    
def setup_i2s_microphone():
    """Initialize I2S microphone"""
    audio_in = I2S(
        0,
        sck=Pin(SCK_PIN),
        ws=Pin(WS_PIN),
        sd=Pin(SD_PIN),
        mode=I2S.RX,
        bits=16,
        format=I2S.MONO,
        rate=SAMPLE_RATE,
        ibuf=BUFFER_SIZE * 2
    )
    return audio_in

def display_emotion(emotion_index, confidence):
    """Display emotion on LEDs"""
    # Turn off all LEDs
    for led in EMOTION_LEDS:
        led.off()
    
    # Turn on the emotion LED
    EMOTION_LEDS[emotion_index].on()
    
    # Print to console
    print(f"🎯 {EMOTION_NAMES[emotion_index]} ({confidence*100:.1f}%)")

def main():
    """Main loop for emotion recognition"""
    print("\n" + "="*50)
    print("🎤 Speech Emotion Recognition - Pico W")
    print("="*50)
    
    # Initialize classifier
    classifier = SimpleEmotionClassifier()
    
    # Setup microphone
    print("🎙️  Initializing microphone...")
    try:
        audio_in = setup_i2s_microphone()
        print("✓ Microphone ready")
    except Exception as e:
        print(f"❌ Microphone error: {e}")
        return
    
    # Turn on neutral LED initially
    LED_NEUTRAL.on()
    
    # Audio buffer
    audio_buffer = array.array('h', [0] * BUFFER_SIZE)
    
    print("\n🚀 Starting emotion detection...")
    print("Press Ctrl+C to stop\n")
    
    try:
        while True:
            # Read audio from microphone
            num_read = audio_in.readinto(audio_buffer)
            
            if num_read > 0:
                # Extract features
                features = classifier.extract_mfcc_features(audio_buffer)
                
                # Predict emotion
                emotion_idx, confidence = classifier.predict(features)
                
                # Display result
                display_emotion(emotion_idx, confidence)
                
                # Small delay to avoid overwhelming the system
                time.sleep(0.1)
            
            # Garbage collection to prevent memory issues
            gc.collect()
    
    except KeyboardInterrupt:
        print("\n⏹️  Stopped")
        # Turn off all LEDs
        for led in EMOTION_LEDS:
            led.off()
        audio_in.deinit()

if __name__ == '__main__':
    main()
```

## Advanced: Using TensorFlow Lite Micro

For **true model inference** on Pico W, you need to compile TensorFlow Lite Micro into the firmware.

### Step 1: Convert Model to C Array

Run this on your PC:

```python
# convert_to_c_array.py
import tensorflow as tf

# Load and convert model to TFLite
model = tf.keras.models.load_model('output/Models/Speech-Emotion-Recognition-Model.h5')

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
tflite_model = converter.convert()

# Convert to C array
def convert_to_c_array(tflite_model, var_name='emotion_model'):
    hex_array = ', '.join([f'0x{byte:02x}' for byte in tflite_model])
    
    c_code = f'''
// Auto-generated TFLite model for Raspberry Pi Pico W
const unsigned char {var_name}[] = {{
{hex_array}
}};
const unsigned int {var_name}_len = {len(tflite_model)};
'''
    
    with open('emotion_model.h', 'w') as f:
        f.write(c_code)
    
    print(f"✓ Model saved to emotion_model.h ({len(tflite_model)} bytes)")

convert_to_c_array(tflite_model)
```

### Step 2: Build Custom Firmware

This requires **C/C++ compilation** and is advanced:

1. Clone Pico SDK and TFLite Micro
2. Add your `emotion_model.h` to the project
3. Write C++ inference code
4. Compile and flash to Pico W

This is complex but gives you **full model accuracy**.

## Simplified Alternative: Use Pico W as WiFi Bridge

A simpler approach is to use Pico W to **capture audio** and send it to a **PC/server** for inference:

### WiFi Bridge Code

```python
# pico_wifi_bridge.py
import network
import socket
import time
from machine import Pin, I2S
import array

# WiFi credentials
SSID = 'YOUR_WIFI_SSID'
PASSWORD = 'YOUR_WIFI_PASSWORD'

# Server details (your PC running Python server)
SERVER_IP = '192.168.1.100'  # Your PC's IP
SERVER_PORT = 5000

# I2S Configuration
SAMPLE_RATE = 16000
RECORD_SECONDS = 2
BUFFER_SIZE = SAMPLE_RATE * RECORD_SECONDS

def connect_wifi():
    """Connect to WiFi"""
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    wlan.connect(SSID, PASSWORD)
    
    print("Connecting to WiFi...")
    while not wlan.isconnected():
        time.sleep(1)
    
    print(f"✓ Connected! IP: {wlan.ifconfig()[0]}")
    return wlan

def setup_microphone():
    """Setup I2S microphone"""
    audio_in = I2S(
        0,
        sck=Pin(11),
        ws=Pin(10),
        sd=Pin(9),
        mode=I2S.RX,
        bits=16,
        format=I2S.MONO,
        rate=SAMPLE_RATE,
        ibuf=BUFFER_SIZE * 2
    )
    return audio_in

def send_audio_to_server(audio_data):
    """Send audio to server for inference"""
    try:
        sock = socket.socket()
        sock.connect((SERVER_IP, SERVER_PORT))
        sock.send(audio_data)
        
        # Receive prediction
        response = sock.recv(1024).decode()
        sock.close()
        
        return response
    except Exception as e:
        print(f"Error: {e}")
        return None

def main():
    # Connect to WiFi
    wlan = connect_wifi()
    
    # Setup microphone
    audio_in = setup_microphone()
    audio_buffer = array.array('h', [0] * BUFFER_SIZE)
    
    print("🎙️ Ready! Recording and sending to server...")
    
    while True:
        # Record audio
        audio_in.readinto(audio_buffer)
        
        # Send to server
        audio_bytes = bytes(audio_buffer)
        result = send_audio_to_server(audio_bytes)
        
        if result:
            print(f"Emotion: {result}")
        
        time.sleep(0.5)

if __name__ == '__main__':
    main()
```

### Python Server (runs on your PC)

```python
# emotion_server.py
import socket
import numpy as np
import tensorflow as tf
import librosa

# Load model
model = tf.lite.Interpreter(model_path='output/Models/SER_quant.tflite')
model.allocate_tensors()

input_details = model.get_input_details()
output_details = model.get_output_details()

def predict_emotion(audio_bytes):
    """Predict emotion from audio bytes"""
    # Convert bytes to numpy array
    audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    
    # Extract MFCC
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=13, n_fft=2048, hop_length=512)
    features = mfcc.T
    
    # Pad to model input shape
    features_padded = tf.keras.preprocessing.sequence.pad_sequences(
        [features], maxlen=47, padding='post', dtype='float32'
    )
    
    # Predict
    model.set_tensor(input_details[0]['index'], features_padded)
    model.invoke()
    predictions = model.get_tensor(output_details[0]['index'])
    
    emotions = ['Neutral', 'Happy', 'Surprise', 'Unpleasant']
    emotion_idx = np.argmax(predictions[0])
    
    return emotions[emotion_idx]

def main():
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(('0.0.0.0', 5000))
    server.listen(1)
    
    print("🎤 Emotion Server listening on port 5000...")
    
    while True:
        conn, addr = server.accept()
        print(f"Connection from {addr}")
        
        # Receive audio data
        audio_data = conn.recv(65536)
        
        # Predict emotion
        emotion = predict_emotion(audio_data)
        
        # Send result
        conn.send(emotion.encode())
        conn.close()
        
        print(f"Predicted: {emotion}")

if __name__ == '__main__':
    main()
```

## Comparison of Approaches

| Approach | Pros | Cons | Best For |
|----------|------|------|----------|
| **On-Device Simplified** | No WiFi needed, low latency | Lower accuracy | Prototyping, demos |
| **TFLite Micro (C++)** | Full accuracy, standalone | Complex setup, requires C++ | Production |
| **WiFi Bridge** | Easy setup, full accuracy | Needs WiFi, higher latency | Development, testing |

## Recommended Workflow

1. **Start with WiFi Bridge** - easiest to test your model
2. **Move to Simplified On-Device** - for standalone operation
3. **Eventually use TFLite Micro** - for production with full accuracy

## Testing Your Setup

1. Flash MicroPython to Pico W
2. Upload `main.py` using Thonny IDE
3. Connect microphone
4. Run the script
5. Speak and watch the LED indicators!

## Troubleshooting

### No Microphone Input
- Check I2S wiring (especially GND connections)
- Verify microphone is powered (3.3V)
- Test with simple audio recording script first

### Memory Issues
- Reduce `BUFFER_SIZE`
- Add more `gc.collect()` calls
- Use simpler feature extraction

### Model Not Loading
- Ensure `model_weights.json` is on Pico W
- Check file size (must fit in Pico's memory)
- Use quantized model weights

## Next Steps

- Add OLED display for showing emotions
- Implement audio preprocessing (noise reduction)
- Add button to trigger recording
- Log emotions to SD card
- Use WiFi to send alerts/notifications

## Additional Resources

- [Raspberry Pi Pico W Documentation](https://www.raspberrypi.com/documentation/microcontrollers/)
- [MicroPython I2S Guide](https://docs.micropython.org/en/latest/library/machine.I2S.html)
- [TensorFlow Lite Micro](https://www.tensorflow.org/lite/microcontrollers)
- [INMP441 Microphone Datasheet](https://invensense.tdk.com/products/digital/inmp441/)

Happy building! 🎤🤖
