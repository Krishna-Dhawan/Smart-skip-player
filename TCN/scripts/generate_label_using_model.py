import joblib
import librosa
import numpy as np
import os
import argparse
from tqdm import tqdm

from feature_extraction import extract_features_from_audio, SAMPLE_RATE, HOP_SIZE

# Configuration
MODEL_DIR = '../models/'
MODEL_PATH = os.path.join(MODEL_DIR, 'random_forest_5.joblib')
SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.joblib')
LABEL_MAP = {0: 'pause', 1: 'speech'}

def merge_consecutive_labels(segments):
    """
    Merges consecutive segments that have the same label.
    """
    if not segments:
        return []
    
    merged_segments = []
    curr_seg = segments[0]

    for next_seg in segments[1::]:
        if next_seg['label'] == curr_seg['label'] and abs(next_seg['start'] - curr_seg['end']) < 0.00002:
            curr_seg['end'] = next_seg['end']
        else:
            merged_segments.append(curr_seg)
            curr_seg = next_seg
    
    merged_segments.append(curr_seg)
    return merged_segments

def generate_audacity_labels(audio_path, model, scaler):
    """
    Loads a trained model and an audio file, predicts labels for each frame,
    and generates an Audacity-compatible label file.
    """

    print(f"Loading and processing audio file: {audio_path}...")
    try:
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    except FileNotFoundError:
        print(f"Error loading audio file {audio_path}")
        return

    print("Extracting features...")
    features = extract_features_from_audio(audio, sr)
    if features.shape[0] == 0:
        print("  No features extracted, skipping.")
        return
    
    # scale the features
    features = scaler.transform(features)

    print("Predicting labels...")
    predictions = model.predict(features)

    print("Converting predictions to time segments...")
    segments = []
    current_label = predictions[0]
    segment_start_frame = 0

    for i in range(1, len(predictions)):
        if predictions[i] != current_label:
            start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=HOP_SIZE)
            end_time = librosa.frames_to_time(i, sr=sr, hop_length=HOP_SIZE)
            segments.append({'start': start_time, 'end': end_time, 'label': LABEL_MAP[current_label]})
            segment_start_frame = i
    
    start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=HOP_SIZE)
    end_time = librosa.frames_to_time(len(predictions), sr=sr, hop_length=HOP_SIZE)
    segments.append({'start': start_time, 'end': end_time, 'label': LABEL_MAP[current_label]})

    segments = merge_consecutive_labels(segments)

    # write
    output_filename = os.path.splitext(os.path.basename(audio_path))[0] + "_labels.txt"
    output_path = os.path.join(os.path.dirname(audio_path), output_filename)

    print(f"  Saving labels to {output_path}")
    with open(output_path, 'w') as f:
        for seg in segments:
            f.write(f"{seg['start']:.6f}\t{seg['end']:.6f}\t{seg['label']}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate labels for all WAV files in dir")
    parser.add_argument("audio_directory", help="Path to the directory containing the .wav files")

    args = parser.parse_args()

    if not os.path.isdir(args.audio_directory):
        print(f"Error: Directory not found at {args.audio_directory}")
        exit()
    
    print("Loading Model and Scaler...")
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except FileNotFoundError:
        print(f"Error: Model file not found at {MODEL_PATH}")
        exit()
    
    wav_files = [f for f in os.listdir(args.audio_directory) if f.lower().endswith('.wav')]

    if not wav_files:
        print("No .wav files found in the specified directory.")
        exit()
        
    print(f"Found {len(wav_files)} WAV files to process.")
    
    # Process each file
    for filename in wav_files:
        full_path = os.path.join(args.audio_directory, filename)
        generate_audacity_labels(full_path, model, scaler)

    print("\nBatch processing complete!")
