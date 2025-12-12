"""
Binary Classification Training Script: Excitement vs Other Emotions
Optimized for Raspberry Pi Pico W deployment

This script trains a lightweight model to detect excitement from speech audio.
The model is simplified to fit on microcontroller constraints (<100KB).
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout

import warnings
if not sys.warnoptions:
    warnings.simplefilter("ignore")
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Configuration
NUM_MFCC = 13
N_FFT = 2048
HOP_LENGTH = 512
SAMPLE_RATE = 22050
DOWN_SAMPLE_RATE = 16000
OUTPUT_DIR = 'output/Models'

# Create output directory
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Audio augmentation functions
def noise(data):
    """Add random noise to audio signal"""
    noise_amp = 0.5 * np.random.uniform() * np.amax(data)
    data = data + noise_amp * np.random.normal(size=data.shape[0])
    return data

def stretch(data, rate=0.8):
    """Time-stretch audio signal"""
    return librosa.effects.time_stretch(data, rate=rate)

def pitch(data, sampling_rate, pitch_factor=0.7):
    """Pitch-shift audio signal"""
    return librosa.effects.pitch_shift(data, sr=sampling_rate, n_steps=pitch_factor)

def extract_features(data, sample_rate):
    """Extract MFCC features from audio"""
    mfcc = librosa.feature.mfcc(y=data, sr=sample_rate, n_mfcc=NUM_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
    feature = mfcc.T
    return feature

def load_dataset(data_path_csv='data_path.csv'):
    """
    Load and prepare dataset for binary classification
    
    Returns:
        X: Feature array
        y: Binary labels (1=excited, 0=other)
    """
    print("Loading dataset...")
    
    # Check multiple possible locations
    possible_paths = [data_path_csv, 'output/data_path.csv', 'data_path.csv']
    data_path_csv = None
    for path in possible_paths:
        if os.path.exists(path):
            data_path_csv = path
            break
    
    # Check if preprocessed data exists
    if data_path_csv is None or not os.path.exists(data_path_csv):
        print(f"Error: {data_path_csv} not found!")
        print("\nYou need to either:")
        print("1. Download the datasets (RAVDESS, TESS, SAVEE) and run the notebook to create data_path.csv")
        print("2. Or use the simple data collector script (see below)")
        print("\nTo use your own audio files, organize them like:")
        print("  audio_dataset/")
        print("    excited/")
        print("      file1.wav")
        print("      file2.wav")
        print("    not_excited/")
        print("      file3.wav")
        print("      file4.wav")
        print("\nThen run: python word_data_collector.py")
        sys.exit(1)
    
    aggregated_data = pd.read_csv(data_path_csv)
    print(f"Found {len(aggregated_data)} samples in {data_path_csv}")
    print(f"Sample path from CSV: {aggregated_data.iloc[0]['Path']}")
    
    # Check if files actually exist
    print("\nChecking file paths...")
    valid_files = []
    for idx, row in aggregated_data.iterrows():
        file_path = row['Path']
        # Handle both absolute and relative paths
        if not os.path.exists(file_path):
            # Try as relative path from current directory
            if os.path.exists(os.path.join(os.getcwd(), file_path)):
                file_path = os.path.join(os.getcwd(), file_path)
            else:
                continue
        valid_files.append(idx)
    
    if len(valid_files) == 0:
        print(f"\n❌ ERROR: None of the audio files in {data_path_csv} exist on your system!")
        print(f"\nThe CSV contains paths like: {aggregated_data.iloc[0]['Path']}")
        print("\nPlease ensure the audio files exist at the paths specified in the CSV.")
        print("The notebook should have created data_path.csv with local paths to your datasets/ folder.")
        sys.exit(1)
    
    print(f"✓ Found {len(valid_files)} valid audio files ({len(aggregated_data) - len(valid_files)} missing)")
    
    # Keep only valid files
    aggregated_data = aggregated_data.iloc[valid_files].reset_index(drop=True)
    
    # Binary labeling: 1 for excitement, 0 for everything else
    # Note: You may need to adjust emotion names based on your dataset
    # Common excitement-related emotions: 'surprise', 'happy', 'excited'
    
    print("\nEmotion distribution in dataset:")
    print(aggregated_data['Emotions'].value_counts())
    
    # Create binary labels
    # Adjust this based on what emotions represent "excitement" in your dataset
    excitement_emotions = ['surprise', 2]  # 'surprise' or emotion code 2
    aggregated_data['BinaryLabel'] = aggregated_data['Emotions'].apply(
        lambda x: 1 if x in excitement_emotions else 0
    )
    
    print(f"\nBinary distribution:")
    print(f"Excited samples: {aggregated_data['BinaryLabel'].sum()}")
    print(f"Other samples: {len(aggregated_data) - aggregated_data['BinaryLabel'].sum()}")
    
    if aggregated_data['BinaryLabel'].sum() == 0:
        print("\n⚠ WARNING: No 'excited' samples found! Check your emotion labels.")
        print("Available emotions:", aggregated_data['Emotions'].unique())
    
    # Extract features
    data = {
        "labels": [],
        "features": []
    }
    
    SAMPLE_NUM = len(aggregated_data)
    print(f"\nExtracting features from {SAMPLE_NUM} files...")
    
    successful = 0
    for i in range(SAMPLE_NUM):
        try:
            # Load audio
            signal, sample_rate = librosa.load(aggregated_data.iloc[i]['Path'], sr=SAMPLE_RATE)
            
            # Crop and resample
            start_time = 0.4
            end_time = 1.9
            start_frame = int(start_time * sample_rate)
            end_frame = int(end_time * sample_rate)
            signal = signal[start_frame:end_frame]
            signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=DOWN_SAMPLE_RATE)
            
            # Original with noise
            signal_noised = noise(signal)
            features1 = extract_features(signal_noised, DOWN_SAMPLE_RATE)
            data["features"].append(np.array(features1))
            data['labels'].append(aggregated_data.iloc[i]['BinaryLabel'])
            
            # Augmented: stretch and pitch
            new_data = stretch(signal)
            if len(new_data) > 24000:
                new_data = new_data[:24000]
            data_stretch_pitch = pitch(new_data, DOWN_SAMPLE_RATE)
            features2 = extract_features(data_stretch_pitch, DOWN_SAMPLE_RATE)
            data["features"].append(np.array(features2))
            data['labels'].append(aggregated_data.iloc[i]['BinaryLabel'])
            
            successful += 1
            
            if (i + 1) % 100 == 0:
                print(f'Processing: {i+1}/{SAMPLE_NUM} ({successful} successful)')
                
        except Exception as e:
            print(f"Error processing file {i}: {e}")
            continue
    
    if successful == 0:
        print("\n❌ ERROR: No files were successfully processed!")
        sys.exit(1)
    
    print(f"\n✓ Successfully processed {successful}/{SAMPLE_NUM} files")
    
    if len(data['features']) == 0:
        print("\n❌ ERROR: No features extracted!")
        sys.exit(1)
    
    # Pad sequences BEFORE converting to array (features have variable lengths)
    print("\nPadding sequences to uniform length...")
    X = tf.keras.preprocessing.sequence.pad_sequences(data['features'], padding='post', dtype='float32')
    y = np.asarray(data["labels"])
    
    print(f"\nFinal dataset shape: X={X.shape}, y={y.shape}")
    print(f"Excited samples: {y.sum()}, Other samples: {len(y) - y.sum()}")
    
    return X, y

def build_lightweight_model(input_shape):
    """
    Build a lightweight Conv1D model optimized for Pico W
    Target: <50KB after quantization
    """
    model = Sequential([
        Conv1D(16, 3, activation='relu', input_shape=input_shape, name='conv1d_1'),
        MaxPooling1D(2, name='maxpool_1'),
        Dropout(0.2, name='dropout_1'),
        
        Conv1D(16, 3, activation='relu', name='conv1d_2'),
        MaxPooling1D(2, name='maxpool_2'),
        Dropout(0.2, name='dropout_2'),
        
        Flatten(name='flatten'),
        Dense(16, activation='relu', name='dense_1'),
        Dropout(0.3, name='dropout_3'),
        Dense(1, activation='sigmoid', name='output')  # Binary output
    ])
    
    return model

def train_model(X_train, X_test, X_val, y_train, y_test, y_val):
    """Train the binary classification model"""
    
    # Build model
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lightweight_model(input_shape)
    
    # Compile for binary classification
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()
    
    # Calculate class weights for imbalanced data
    total = len(y_train)
    excited_count = y_train.sum()
    other_count = total - excited_count
    
    weight_for_0 = (1 / other_count) * (total / 2.0) if other_count > 0 else 1.0
    weight_for_1 = (1 / excited_count) * (total / 2.0) if excited_count > 0 else 1.0
    
    class_weight = {0: weight_for_0, 1: weight_for_1}
    print(f"\nClass weights: {class_weight}")
    
    # Train
    EPOCHS = 50
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        batch_size=32,
        epochs=EPOCHS,
        class_weight=class_weight,
        verbose=1
    )
    
    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n{'='*50}")
    print(f"Test Accuracy: {test_acc*100:.2f}%")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"{'='*50}")
    
    # Save model
    model_path = os.path.join(OUTPUT_DIR, 'excitement_detector.h5')
    model.save(model_path)
    print(f"\nModel saved to: {model_path}")
    
    # Plot training history
    plot_training_history(history, EPOCHS)
    
    # Confusion matrix
    y_pred = (model.predict(X_test) > 0.5).astype(int).flatten()
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix: Excitement Detection')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks([0.5, 1.5], ['Other', 'Excited'])
    plt.yticks([0.5, 1.5], ['Other', 'Excited'])
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    plt.show()
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['Other', 'Excited']))
    
    return model, history

def plot_training_history(history, epochs):
    """Plot training and validation accuracy/loss"""
    epochs_range = [i for i in range(epochs)]
    
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    ax[0].plot(epochs_range, history.history['loss'], label='Training Loss')
    ax[0].plot(epochs_range, history.history['val_loss'], label='Validation Loss')
    ax[0].set_title('Training & Validation Loss')
    ax[0].set_xlabel('Epochs')
    ax[0].set_ylabel('Loss')
    ax[0].legend()
    ax[0].grid(True)
    
    # Accuracy
    ax[1].plot(epochs_range, history.history['accuracy'], label='Training Accuracy')
    ax[1].plot(epochs_range, history.history['val_accuracy'], label='Validation Accuracy')
    ax[1].set_title('Training & Validation Accuracy')
    ax[1].set_xlabel('Epochs')
    ax[1].set_ylabel('Accuracy')
    ax[1].legend()
    ax[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'))
    plt.show()

def main():
    """Main training pipeline"""
    print("="*60)
    print("Binary Excitement Detection Training")
    print("Optimized for Raspberry Pi Pico W")
    print("="*60)
    
    # Load and prepare data
    X, y = load_dataset()
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    
    print(f'\nData Split:')
    print(f'  Training: {X_train.shape} with labels {y_train.shape}')
    print(f'  Validation: {X_val.shape} with labels {y_val.shape}')
    print(f'  Testing: {X_test.shape} with labels {y_test.shape}')
    
    # Train model
    model, history = train_model(X_train, X_test, X_val, y_train, y_test, y_val)
    
    print("\n" + "="*60)
    print("Training completed!")
    print("Next step: Run 'convert_to_tflite.py' to convert for Pico W")
    print("="*60)

if __name__ == "__main__":
    main()
