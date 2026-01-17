import pandas as pd
import numpy as np
import librosa
import os
from tqdm import tqdm
import joblib
from sklearn.preprocessing import StandardScaler 

# Import the logic and constants
from feature_extraction import extract_features_from_audio, SAMPLE_RATE, HOP_SIZE

# --- Configuration ---
ANNOTATIONS_PATH = '../train_data/annotations.csv'
SOURCE_AUDIO_DIR = '../train_data/source/' 
OUTPUT_DIR = '../train_data/processed_sequences/' 
SCALER_PATH = '../models/tcn_scaler.joblib' 

os.makedirs(OUTPUT_DIR, exist_ok=True)

annotations = pd.read_csv(ANNOTATIONS_PATH)
files_to_process = annotations.groupby('file_name')

print(f"Found {len(files_to_process)} audio files to process...")

# --- STEP 1: Extract ALL features from ALL files to fit the scaler ---
print("Step 1: Extracting all features to fit the scaler...")
all_features_list = []

for file_name, segments in tqdm(files_to_process):
    # Find the audio file (same logic as before)
    base_file_path = os.path.join(SOURCE_AUDIO_DIR, file_name)
    if not os.path.exists(base_file_path):
        found_file = False
        for batch_dir in os.listdir(SOURCE_AUDIO_DIR):
            potential_path = os.path.join(SOURCE_AUDIO_DIR, batch_dir, file_name)
            if os.path.exists(potential_path):
                base_file_path = potential_path
                found_file = True
                break
        if not found_file:
            print(f"\nWarning: Could not find audio file {file_name}. Skipping.")
            continue
            
    try:
        audio, sr = librosa.load(base_file_path, sr=SAMPLE_RATE)
        features = extract_features_from_audio(audio, sr)
        if features.shape[0] > 0:
            all_features_list.append(features)
    except Exception as e:
        print(f"  Error loading {file_name}: {e}. Skipping.")
        continue

if not all_features_list:
    print("FATAL ERROR: No features were extracted. Cannot fit scaler.")
    exit()

# Combine all features into one massive array
all_features_combined = np.concatenate(all_features_list, axis=0)
print(f"Total frames for scaling: {all_features_combined.shape[0]}")

# --- STEP 2: Fit the scaler on ALL data and save it ---
print(f"Step 2: Fitting scaler and saving to {SCALER_PATH}...")
scaler = StandardScaler()
scaler.fit(all_features_combined)
joblib.dump(scaler, SCALER_PATH)
print("Scaler saved successfully.")

# --- STEP 3: Re-process and save the SCALED sequences ---
print("Step 3: Saving scaled sequences to disk...")
for file_name, segments in tqdm(files_to_process):
    # Find the audio file again
    base_file_path = os.path.join(SOURCE_AUDIO_DIR, file_name)
    if not os.path.exists(base_file_path):
        found_file = False
        for batch_dir in os.listdir(SOURCE_AUDIO_DIR):
            potential_path = os.path.join(SOURCE_AUDIO_DIR, batch_dir, file_name)
            if os.path.exists(potential_path):
                base_file_path = potential_path
                found_file = True
                break
        if not found_file:
            continue # Already warned in first pass
            
    try:
        audio, sr = librosa.load(base_file_path, sr=SAMPLE_RATE)
        features = extract_features_from_audio(audio, sr)
        if features.shape[0] == 0:
            continue

        # Scale features using our newly fitted scaler
        scaled_features = scaler.transform(features)
        num_frames = scaled_features.shape[0]

        # Create label array
        labels = np.zeros(num_frames, dtype=int)
        for index, row in segments.iterrows():
            if row['label'] == 'speech':
                start_frame = max(0, librosa.time_to_frames(row['start_time'], sr=sr, hop_length=HOP_SIZE))
                end_frame = min(num_frames, librosa.time_to_frames(row['end_time'], sr=sr, hop_length=HOP_SIZE))
                if start_frame < end_frame:
                    labels[start_frame:end_frame] = 1

        # Save the SCALED features and labels
        min_len = min(len(scaled_features), len(labels))
        base_name_only = os.path.basename(file_name)
        output_file_base = os.path.splitext(base_name_only)[0]
        
        np.save(os.path.join(OUTPUT_DIR, f"{output_file_base}_features.npy"), scaled_features[:min_len])
        np.save(os.path.join(OUTPUT_DIR, f"{output_file_base}_labels.npy"), labels[:min_len])

    except Exception as e:
        print(f"  Error processing {file_name} in Step 3: {e}.")
        continue

print("\nPre-processing for sequence models complete.")