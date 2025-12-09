"""
Word-Level Audio Data Collector

This script helps you organize and prepare audio files for training
a word-level speech emotion recognition model.

Usage:
    python word_data_collector.py --word_dir ./data/my_word --validate

Features:
    - Validates audio file format and quality
    - Checks proper directory structure
    - Reports statistics on your dataset
    - Optionally record new samples directly
"""

import os
import argparse
import librosa
import soundfile as sf
import sounddevice as sd
import numpy as np
from pathlib import Path


class WordDataCollector:
    """Helper class for managing word-level emotion audio data"""
    
    EMOTIONS = ['neutral', 'happy', 'surprise', 'unpleasant']
    SAMPLE_RATE = 16000
    MIN_SAMPLES_PER_EMOTION = 30
    
    def __init__(self, word_dir):
        self.word_dir = Path(word_dir)
        self.word_name = self.word_dir.name
        
    def create_directory_structure(self):
        """Create the required directory structure for a word"""
        print(f"Creating directory structure for word: {self.word_name}")
        
        for emotion in self.EMOTIONS:
            emotion_dir = self.word_dir / emotion
            emotion_dir.mkdir(parents=True, exist_ok=True)
            print(f"  ✓ Created: {emotion_dir}")
        
        print("\nDirectory structure created successfully!")
        print(f"\nNow record audio files in each emotion folder:")
        for emotion in self.EMOTIONS:
            print(f"  - {self.word_dir / emotion}")
    
    def validate_dataset(self):
        """Validate the dataset structure and audio files"""
        print(f"\n{'='*60}")
        print(f"Validating dataset for word: {self.word_name}")
        print(f"{'='*60}\n")
        
        if not self.word_dir.exists():
            print(f"❌ Error: Directory {self.word_dir} does not exist")
            print(f"   Run with --create flag to create directory structure")
            return False
        
        total_files = 0
        issues = []
        stats = {}
        
        for emotion in self.EMOTIONS:
            emotion_dir = self.word_dir / emotion
            
            if not emotion_dir.exists():
                issues.append(f"Missing directory: {emotion_dir}")
                continue
            
            # Get all audio files
            audio_files = list(emotion_dir.glob("*.wav"))
            num_files = len(audio_files)
            total_files += num_files
            
            # Validate each file
            durations = []
            invalid_files = []
            
            for audio_file in audio_files:
                try:
                    audio, sr = librosa.load(audio_file, sr=None)
                    duration = len(audio) / sr
                    durations.append(duration)
                    
                    # Check duration
                    if duration < 0.2 or duration > 2.0:
                        invalid_files.append(f"{audio_file.name} (duration: {duration:.2f}s)")
                    
                except Exception as e:
                    invalid_files.append(f"{audio_file.name} (error: {str(e)})")
            
            # Store statistics
            stats[emotion] = {
                'count': num_files,
                'durations': durations,
                'invalid': invalid_files
            }
            
            # Report
            status = "✓" if num_files >= self.MIN_SAMPLES_PER_EMOTION else "⚠"
            print(f"{status} {emotion.capitalize():12} : {num_files:3} files", end="")
            
            if durations:
                avg_duration = np.mean(durations)
                print(f"  (avg duration: {avg_duration:.2f}s)", end="")
            
            if num_files < self.MIN_SAMPLES_PER_EMOTION:
                print(f"  [Need {self.MIN_SAMPLES_PER_EMOTION - num_files} more]", end="")
            
            print()
            
            if invalid_files:
                print(f"   ⚠ Issues found:")
                for invalid in invalid_files[:5]:  # Show first 5
                    print(f"      - {invalid}")
                if len(invalid_files) > 5:
                    print(f"      ... and {len(invalid_files) - 5} more")
        
        # Summary
        print(f"\n{'-'*60}")
        print(f"Total files: {total_files}")
        print(f"Minimum recommended: {self.MIN_SAMPLES_PER_EMOTION * len(self.EMOTIONS)}")
        
        if total_files >= self.MIN_SAMPLES_PER_EMOTION * len(self.EMOTIONS):
            print("✓ Dataset looks good! Ready for training.")
            return True
        else:
            print("⚠ Dataset needs more samples for robust training.")
            return False
    
    def record_samples(self, emotion, num_samples=10, duration=1.0):
        """Record audio samples for a specific emotion"""
        print(f"\nRecording {num_samples} samples for emotion: {emotion}")
        print(f"Duration: {duration} seconds per sample")
        print("=" * 60)
        
        emotion_dir = self.word_dir / emotion
        emotion_dir.mkdir(parents=True, exist_ok=True)
        
        # Get next file number
        existing_files = list(emotion_dir.glob(f"{self.word_name}_{emotion}_*.wav"))
        start_num = len(existing_files) + 1
        
        for i in range(num_samples):
            sample_num = start_num + i
            filename = f"{self.word_name}_{emotion}_{sample_num:03d}.wav"
            filepath = emotion_dir / filename
            
            input(f"\n[{i+1}/{num_samples}] Press ENTER to record '{self.word_name}' with {emotion} emotion...")
            
            print("🎤 Recording... ", end="", flush=True)
            
            # Record audio
            audio = sd.rec(
                int(duration * self.SAMPLE_RATE),
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype='float32'
            )
            sd.wait()
            
            print("Done! ✓")
            
            # Save audio
            sf.write(filepath, audio, self.SAMPLE_RATE)
            print(f"   Saved: {filename}")
            
            # Play back for verification
            verify = input("   Play back? (y/n): ").lower()
            if verify == 'y':
                print("   Playing...")
                sd.play(audio, self.SAMPLE_RATE)
                sd.wait()
                
                # Option to re-record
                redo = input("   Keep this recording? (y/n): ").lower()
                if redo == 'n':
                    os.remove(filepath)
                    print("   Deleted. Let's try again.")
                    i -= 1  # Repeat this iteration
        
        print(f"\n✓ Finished recording {num_samples} samples!")
        print(f"  Files saved to: {emotion_dir}")
    
    def export_filelist(self, output_file='word_data_paths.csv'):
        """Export a CSV file with all audio paths and labels"""
        import pandas as pd
        
        data = {'Path': [], 'Emotions': [], 'Word': []}
        
        for emotion in self.EMOTIONS:
            emotion_dir = self.word_dir / emotion
            if emotion_dir.exists():
                audio_files = list(emotion_dir.glob("*.wav"))
                for audio_file in audio_files:
                    data['Path'].append(str(audio_file.absolute()))
                    data['Emotions'].append(emotion)
                    data['Word'].append(self.word_name)
        
        df = pd.DataFrame(data)
        output_path = self.word_dir.parent / output_file
        df.to_csv(output_path, index=False)
        
        print(f"\n✓ Exported file list to: {output_path}")
        print(f"  Total entries: {len(df)}")
        
        return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Word-Level Audio Data Collector for Speech Emotion Recognition"
    )
    
    parser.add_argument(
        '--word_dir',
        type=str,
        required=True,
        help='Directory for the word (e.g., ./data/hello)'
    )
    
    parser.add_argument(
        '--create',
        action='store_true',
        help='Create directory structure for the word'
    )
    
    parser.add_argument(
        '--validate',
        action='store_true',
        help='Validate the dataset'
    )
    
    parser.add_argument(
        '--record',
        type=str,
        choices=['neutral', 'happy', 'surprise', 'unpleasant'],
        help='Record samples for a specific emotion'
    )
    
    parser.add_argument(
        '--num_samples',
        type=int,
        default=10,
        help='Number of samples to record (default: 10)'
    )
    
    parser.add_argument(
        '--duration',
        type=float,
        default=1.0,
        help='Duration of each recording in seconds (default: 1.0)'
    )
    
    parser.add_argument(
        '--export',
        action='store_true',
        help='Export file list to CSV'
    )
    
    args = parser.parse_args()
    
    # Create collector instance
    collector = WordDataCollector(args.word_dir)
    
    # Execute requested actions
    if args.create:
        collector.create_directory_structure()
    
    if args.validate:
        collector.validate_dataset()
    
    if args.record:
        try:
            collector.record_samples(
                emotion=args.record,
                num_samples=args.num_samples,
                duration=args.duration
            )
        except KeyboardInterrupt:
            print("\n\nRecording cancelled by user.")
        except Exception as e:
            print(f"\n❌ Error during recording: {e}")
            print("Make sure your microphone is connected and working.")
    
    if args.export:
        collector.export_filelist()
    
    # If no action specified, show help
    if not any([args.create, args.validate, args.record, args.export]):
        parser.print_help()
        print("\nExample usage:")
        print("  # Create directory structure")
        print("  python word_data_collector.py --word_dir ./data/hello --create")
        print("\n  # Record 20 samples of 'happy' emotion")
        print("  python word_data_collector.py --word_dir ./data/hello --record happy --num_samples 20")
        print("\n  # Validate dataset")
        print("  python word_data_collector.py --word_dir ./data/hello --validate")
        print("\n  # Export file list")
        print("  python word_data_collector.py --word_dir ./data/hello --export")


if __name__ == "__main__":
    main()
