# Raspberry Pi Pico W Deployment Guide
## Excitement Detection with TensorFlow Lite Micro

This guide walks you through deploying your trained excitement detection model to Raspberry Pi Pico W.

---

## 📋 Prerequisites

### Hardware Required
- **Raspberry Pi Pico W** board
- **Microphone module** (one of the following):
  - INMP441 I2S MEMS Microphone
  - MAX4466 Analog Microphone
  - PDM MEMS Microphone (SPH0645)
- Micro USB cable
- Breadboard and jumper wires

### Software Required
- Arduino IDE 2.0+ or PlatformIO
- Raspberry Pi Pico Arduino Core
- TensorFlow Lite Micro library
- `xxd` utility (for converting model to C header)

---

## 🔧 Step 1: Convert Model to C Header

After training and converting your model to TFLite, convert it to a C header file:

### Windows (Git Bash or WSL):
```bash
xxd -i output/Models/excitement_detector_quant.tflite > model_data.h
```

### Linux/Mac:
```bash
xxd -i output/Models/excitement_detector_quant.tflite > model_data.h
```

### Manual Alternative (if xxd not available):
Use the Python script below:

```python
# convert_to_header.py
import os

def convert_to_c_array(tflite_file, output_file):
    with open(tflite_file, 'rb') as f:
        data = f.read()
    
    # Create C array
    hex_array = ', '.join([f'0x{b:02x}' for b in data])
    
    # Write header file
    with open(output_file, 'w') as f:
        f.write('// Auto-generated model data\n')
        f.write('#ifndef MODEL_DATA_H\n')
        f.write('#define MODEL_DATA_H\n\n')
        f.write(f'const unsigned int model_len = {len(data)};\n')
        f.write('const unsigned char model_data[] = {\n')
        f.write('  ' + hex_array)
        f.write('\n};\n\n')
        f.write('#endif  // MODEL_DATA_H\n')
    
    print(f"Converted {len(data)} bytes to {output_file}")

# Usage
convert_to_c_array('output/Models/excitement_detector_quant.tflite', 'model_data.h')
```

---

## 🔌 Step 2: Hardware Setup

### Option A: I2S Microphone (INMP441)

**Wiring:**
```
INMP441          Pico W
--------------------------
VDD      →       3.3V (Pin 36)
GND      →       GND (Pin 38)
SD       →       GP20 (Pin 26)
WS       →       GP21 (Pin 27)
SCK      →       GP22 (Pin 29)
L/R      →       GND (for left channel)
```

### Option B: Analog Microphone (MAX4466)

**Wiring:**
```
MAX4466          Pico W
--------------------------
VCC      →       3.3V (Pin 36)
GND      →       GND (Pin 38)
OUT      →       GP26 (ADC0, Pin 31)
```

---

## 💻 Step 3: Arduino IDE Setup

### Install Pico Support

1. **Open Arduino IDE**
2. **Go to:** `File` → `Preferences`
3. **Add Board Manager URL:**
   ```
   https://github.com/earlephilhower/arduino-pico/releases/download/global/package_rp2040_index.json
   ```
4. **Install Board:**
   - `Tools` → `Board` → `Board Manager`
   - Search for "Raspberry Pi Pico"
   - Install "Raspberry Pi Pico/RP2040" by Earle F. Philhower

### Install TensorFlow Lite Library

1. **Go to:** `Sketch` → `Include Library` → `Manage Libraries`
2. **Search for:** "TensorFlowLite_ESP32" or "TensorFlow Lite Micro"
3. **Install** the library

**Alternative:** Download from [TensorFlow Lite Micro GitHub](https://github.com/tensorflow/tflite-micro-arduino-examples)

---

## 📝 Step 4: Arduino Sketch

Create a new sketch with the following code:

### Main Sketch: `excitement_detector_pico.ino`

```cpp
/*
 * Excitement Detection on Raspberry Pi Pico W
 * Using TensorFlow Lite Micro
 */

#include <TensorFlowLite.h>
#include "model_data.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Audio configuration
#define SAMPLE_RATE 16000
#define AUDIO_DURATION_MS 1500  // 1.5 seconds
#define AUDIO_SAMPLES (SAMPLE_RATE * AUDIO_DURATION_MS / 1000)
#define NUM_MFCC 13
#define FRAME_LENGTH 47  // Expected by model

// TensorFlow Lite globals
namespace {
  tflite::ErrorReporter* error_reporter = nullptr;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;

  // Tensor arena size (adjust based on model needs)
  constexpr int kTensorArenaSize = 50 * 1024;  // 50KB
  uint8_t tensor_arena[kTensorArenaSize];
}

// Audio buffer
int16_t audio_buffer[AUDIO_SAMPLES];

void setup() {
  Serial.begin(115200);
  while (!Serial) delay(10);
  
  Serial.println("Excitement Detector - Raspberry Pi Pico W");
  Serial.println("==========================================");
  
  // Initialize TensorFlow Lite
  static tflite::MicroErrorReporter micro_error_reporter;
  error_reporter = &micro_error_reporter;
  
  // Load model
  model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.println("Model schema version mismatch!");
    return;
  }
  Serial.println("✓ Model loaded");
  
  // Create ops resolver
  static tflite::AllOpsResolver resolver;
  
  // Create interpreter
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;
  
  // Allocate tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    Serial.println("Tensor allocation failed!");
    return;
  }
  Serial.println("✓ Tensors allocated");
  
  // Get input/output tensors
  input = interpreter->input(0);
  output = interpreter->output(0);
  
  Serial.print("Input shape: ");
  Serial.print(input->dims->data[1]);
  Serial.print(" x ");
  Serial.println(input->dims->data[2]);
  
  Serial.print("Input type: ");
  Serial.println(input->type == kTfLiteInt8 ? "INT8" : "FLOAT32");
  
  // Initialize microphone
  if (!initMicrophone()) {
    Serial.println("Microphone initialization failed!");
    return;
  }
  Serial.println("✓ Microphone initialized");
  
  Serial.println("\nReady! Starting detection...\n");
}

void loop() {
  // Capture audio
  captureAudio();
  
  // Extract MFCC features
  float features[FRAME_LENGTH][NUM_MFCC];
  extractMFCC(audio_buffer, AUDIO_SAMPLES, features);
  
  // Prepare input tensor
  prepareInput(features);
  
  // Run inference
  unsigned long start_time = millis();
  TfLiteStatus invoke_status = interpreter->Invoke();
  unsigned long inference_time = millis() - start_time;
  
  if (invoke_status != kTfLiteOk) {
    Serial.println("Inference failed!");
    return;
  }
  
  // Get prediction
  float prediction = dequantize(output);
  bool is_excited = prediction > 0.5;
  float confidence = (is_excited ? prediction : 1.0 - prediction) * 100.0;
  
  // Display results
  Serial.print("Prediction: ");
  Serial.print(is_excited ? "🎉 EXCITED" : "😐 NOT EXCITED");
  Serial.print(" | Confidence: ");
  Serial.print(confidence, 1);
  Serial.print("% | Inference: ");
  Serial.print(inference_time);
  Serial.println(" ms");
  
  // Optional: LED feedback
  digitalWrite(LED_BUILTIN, is_excited ? HIGH : LOW);
  
  delay(500);  // Detection every 0.5 seconds
}

bool initMicrophone() {
  // TODO: Initialize I2S or ADC for microphone
  // This depends on your specific microphone module
  
  // For I2S microphone (INMP441):
  // Configure I2S pins and settings
  
  // For analog microphone (MAX4466):
  // Configure ADC
  pinMode(26, INPUT);  // ADC0
  
  return true;
}

void captureAudio() {
  // TODO: Capture audio from microphone
  
  // For analog microphone:
  for (int i = 0; i < AUDIO_SAMPLES; i++) {
    audio_buffer[i] = analogRead(26) - 512;  // Center around zero
    delayMicroseconds(1000000 / SAMPLE_RATE);
  }
  
  // For I2S microphone:
  // Use I2S DMA to capture audio buffer
}

void extractMFCC(int16_t* audio, int length, float features[FRAME_LENGTH][NUM_MFCC]) {
  // TODO: Implement MFCC extraction
  // This is a placeholder - you need a proper MFCC library
  
  // Option 1: Use pre-compiled MFCC library
  // Option 2: Implement basic FFT + Mel filterbank
  
  // For now, fill with dummy data (replace with actual MFCC)
  for (int i = 0; i < FRAME_LENGTH; i++) {
    for (int j = 0; j < NUM_MFCC; j++) {
      features[i][j] = 0.0;  // Replace with actual MFCC
    }
  }
}

void prepareInput(float features[FRAME_LENGTH][NUM_MFCC]) {
  if (input->type == kTfLiteInt8) {
    // Quantize input
    int8_t* input_data = input->data.int8;
    float scale = input->params.scale;
    int zero_point = input->params.zero_point;
    
    for (int i = 0; i < FRAME_LENGTH; i++) {
      for (int j = 0; j < NUM_MFCC; j++) {
        int idx = i * NUM_MFCC + j;
        input_data[idx] = static_cast<int8_t>(features[i][j] / scale + zero_point);
      }
    }
  } else {
    // Float input
    float* input_data = input->data.f;
    for (int i = 0; i < FRAME_LENGTH; i++) {
      for (int j = 0; j < NUM_MFCC; j++) {
        int idx = i * NUM_MFCC + j;
        input_data[idx] = features[i][j];
      }
    }
  }
}

float dequantize(TfLiteTensor* tensor) {
  if (tensor->type == kTfLiteInt8) {
    int8_t value = tensor->data.int8[0];
    float scale = tensor->params.scale;
    int zero_point = tensor->params.zero_point;
    return (value - zero_point) * scale;
  } else {
    return tensor->data.f[0];
  }
}
```

---

## ⚙️ Step 5: MFCC Implementation

The MFCC extraction is the most complex part. Here are your options:

### Option A: Use Existing Library

Add the **Aquila DSP** library or similar:
```bash
# In Arduino IDE: Sketch → Include Library → Manage Libraries
# Search for: "Aquila" or "kissfft"
```

### Option B: Use Edge Impulse

Deploy through Edge Impulse for automatic MFCC handling:
1. Upload your data to Edge Impulse
2. Train with MFCC processing block
3. Download optimized Pico W library
4. Use their pre-built inference code

### Option C: Pre-compute Features (Testing Only)

For initial testing, you can pre-compute MFCC on PC and send via Serial:

```python
# pc_side_test.py
import librosa
import numpy as np
import serial

ser = serial.Serial('COM3', 115200)  # Adjust port

audio, sr = librosa.load('test.wav', sr=16000)
mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
mfcc = mfcc.T[:47]  # First 47 frames

# Send to Pico
for frame in mfcc:
    for coef in frame:
        ser.write(struct.pack('f', coef))
```

---

## 🔍 Step 6: Upload and Test

1. **Connect Pico W** via USB
2. **Select Board:**
   - `Tools` → `Board` → `Raspberry Pi Pico W`
3. **Select Port:**
   - `Tools` → `Port` → (your COM port)
4. **Upload:**
   - Click "Upload" button
5. **Open Serial Monitor:**
   - `Tools` → `Serial Monitor`
   - Baud rate: 115200

---

## 🐛 Troubleshooting

### Model Too Large
```
Error: Tensor arena too small
```
**Solution:** Increase `kTensorArenaSize` or reduce model complexity

### Out of Memory
```
Error: Allocation failed
```
**Solution:** 
- Use INT8 quantization
- Reduce audio buffer size
- Optimize MFCC computation

### Poor Accuracy
**Solutions:**
- Check microphone quality
- Adjust audio gain
- Verify MFCC matches training preprocessing
- Re-train with more data

### Slow Inference
**Solutions:**
- Use quantized model (INT8)
- Reduce input size
- Optimize MFCC computation

---

## 📊 Performance Expectations

With properly optimized model:

| Metric | Value |
|--------|-------|
| Model Size | 30-50 KB |
| Inference Time | 50-150 ms |
| Memory Usage | ~100 KB total |
| Accuracy | 75-85% |

---

## 🚀 Next Steps

1. **Add WiFi functionality** to send results to cloud
2. **Implement local alarm/notification** when excitement detected
3. **Add battery power** for portable use
4. **Optimize MFCC** for faster real-time processing
5. **Train on more data** to improve accuracy

---

## 📚 Additional Resources

- [TensorFlow Lite Micro Documentation](https://www.tensorflow.org/lite/microcontrollers)
- [Raspberry Pi Pico Documentation](https://www.raspberrypi.com/documentation/microcontrollers/)
- [Edge Impulse Tutorials](https://docs.edgeimpulse.com/)
- [Arduino Pico Core](https://github.com/earlephilhower/arduino-pico)

---

## ❓ Common Questions

**Q: Can I use WiFi while running inference?**
A: Yes, but inference and WiFi shouldn't run simultaneously due to memory constraints.

**Q: How long does battery last?**
A: Depends on usage. Continuous detection: ~6-8 hours with 2000mAh battery.

**Q: Can I detect multiple emotions?**
A: Yes, but you'll need a more complex model which may not fit on Pico W.

**Q: What sample rate should I use?**
A: 16kHz is recommended for speech. Lower rates (8kHz) use less memory but reduce accuracy.

---

**Need help?** Check the issues section or refer to existing documentation in this repository.
