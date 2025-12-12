"""
Prepare Local Dataset for Binary Excitement Detection

This script helps you organize your own audio files for training.
"""

import os
import pandas as pd
import sys

def create_dataset_csv(audio_root_dir, output_csv='output/data_path.csv'):
    """
    Create dataset CSV from local audio files organized by emotion
    
    Expected structure:
    audio_root_dir/
        excited/  (or surprise/)
            file1.wav
            file2.wav
        not_excited/  (or neutral/, happy/, sad/, angry/)
            file3.wav
            file4.wav
    """
    
    print("="*60)
    print("Local Dataset Preparation")
    print("="*60)
    
    if not os.path.exists(audio_root_dir):
        print(f"\n❌ Error: Directory not found: {audio_root_dir}")
        print("\nPlease create a folder structure like:")
        print("  audio_dataset/")
        print("    excited/")
        print("      excited1.wav")
        print("      excited2.wav")
        print("    not_excited/")
        print("      other1.wav")
        print("      other2.wav")
        sys.exit(1)
    
    # Emotion mapping
    emotion_folders = {
        'excited': 'surprise',  # Will be labeled as 1 (excited)
        'surprise': 'surprise',  # Will be labeled as 1 (excited)
        'not_excited': 'neutral',  # Will be labeled as 0 (not excited)
        'neutral': 'neutral',
        'happy': 'happy',
        'sad': 'sad',
        'angry': 'angry',
        'fear': 'fear'
    }
    
    data = []
    
    print(f"\nScanning directory: {audio_root_dir}")
    print("-" * 60)
    
    for folder in os.listdir(audio_root_dir):
        folder_path = os.path.join(audio_root_dir, folder)
        
        if not os.path.isdir(folder_path):
            continue
        
        emotion = emotion_folders.get(folder.lower(), folder.lower())
        file_count = 0
        
        for file in os.listdir(folder_path):
            if file.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
                file_path = os.path.join(folder_path, file)
                data.append({
                    'Path': file_path,
                    'Emotions': emotion
                })
                file_count += 1
        
        print(f"  {folder:.<30} {file_count} files")
    
    if len(data) == 0:
        print("\n❌ Error: No audio files found!")
        print("\nSupported formats: .wav, .mp3, .flac, .ogg")
        sys.exit(1)
    
    # Create DataFrame
    df = pd.DataFrame(data)
    
    # Create output directory
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    # Save CSV
    df.to_csv(output_csv, index=False)
    
    print("-" * 60)
    print(f"\n✓ Created dataset CSV: {output_csv}")
    print(f"  Total files: {len(df)}")
    print(f"\nEmotion distribution:")
    print(df['Emotions'].value_counts())
    
    # Check for excitement samples
    excitement_count = df[df['Emotions'].isin(['surprise', 'excited'])].shape[0]
    other_count = len(df) - excitement_count
    
    print(f"\nBinary distribution:")
    print(f"  Excited (surprise): {excitement_count}")
    print(f"  Not excited (other): {other_count}")
    
    if excitement_count == 0:
        print("\n⚠ WARNING: No 'excited' or 'surprise' samples found!")
        print("Make sure you have a folder named 'excited' or 'surprise'")
    elif excitement_count < 50:
        print(f"\n⚠ WARNING: Only {excitement_count} excited samples!")
        print("You need at least 50-100 samples per class for good results")
    
    print("\n" + "="*60)
    print("Next step: Run training script")
    print("  python train_binary_excitement.py")
    print("="*60)
    
    return df

def download_sample_dataset():
    """Instructions for downloading datasets"""
    print("\n" + "="*60)
    print("Download Public Datasets")
    print("="*60)
    
    print("\nOption 1: Download from Kaggle")
    print("-" * 60)
    print("1. Create Kaggle account: https://www.kaggle.com/")
    print("2. Install Kaggle CLI: pip install kaggle")
    print("3. Download API token from: https://www.kaggle.com/settings")
    print("4. Place kaggle.json in: ~/.kaggle/ (Linux/Mac) or C:\\Users\\<username>\\.kaggle\\ (Windows)")
    print("\n5. Download datasets:")
    print("   kaggle datasets download -d uwrfkaggle/ravdess-emotional-speech-audio")
    print("   kaggle datasets download -d ejlok1/toronto-emotional-speech-set-tess")
    print("   kaggle datasets download -d ejlok1/surrey-audiovisual-expressed-emotion-savee")
    print("\n6. Extract and organize files")
    
    print("\n\nOption 2: Record Your Own Audio")
    print("-" * 60)
    print("Use Audacity or similar software to record:")
    print("- Excited speech: 50-100 samples of excited/surprised speech")
    print("- Other emotions: 50-100 samples each of neutral, happy, sad, etc.")
    print("- Format: WAV, 16kHz sample rate, mono")
    print("- Duration: 1-3 seconds per sample")

def main():
    print("\n" + "="*60)
    print("Dataset Preparation Helper")
    print("="*60)
    
    print("\nOptions:")
    print("1. Prepare local audio dataset")
    print("2. Instructions for downloading public datasets")
    print("3. Exit")
    
    choice = input("\nSelect option (1-3): ").strip()
    
    if choice == '1':
        audio_dir = input("\nEnter path to your audio folder: ").strip()
        create_dataset_csv(audio_dir)
    
    elif choice == '2':
        download_sample_dataset()
    
    else:
        print("Exiting...")

if __name__ == "__main__":
    main()
