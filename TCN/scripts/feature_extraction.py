import pandas as pd
import numpy as np
import librosa
import os
from tqdm import tqdm

FRAME_SIZE = 2048
HOP_SIZE = 512
SAMPLE_RATE = 16000 # ffmpeg -i lecture.mp4 -ac 1 -ar 16000 -acodec pcm_s16le extracted_audio.wav


def extract_features_from_audio(audio, sr):
    """
    Extracts combination of features from a raw audio signal.
    """
    mfccs = librosa.feature.mfcc(
        y=audio, 
        sr=sr, 
        n_fft=FRAME_SIZE, 
        hop_length=HOP_SIZE, 
        n_mfcc=13
    )

    rms = librosa.feature.rms(y=audio, frame_length=FRAME_SIZE, hop_length=HOP_SIZE)
    
    zcr = librosa.feature.zero_crossing_rate(y=audio, frame_length=FRAME_SIZE, hop_length=HOP_SIZE)

    spec_cent = librosa.feature.spectral_centroid(y=audio, sr=sr, n_fft=FRAME_SIZE, hop_length=HOP_SIZE)

    all_features = np.hstack([mfccs.T, rms.T, zcr.T, spec_cent.T])
    # Transpose so that each row is a frame and each column is a feature
    return all_features


def process_annotations_and_save():
    """
    Reads the annotations CSV, extracts features for each segment,
    and saves the final feature/label arrays.
    """
    ANNOTATIONS_PATH = '../train_data/annotations.csv'
    SOURCE_AUDIO_DIR = '../train_data/source/Batch0/'
    OUTPUT_DIR = '../train_data/'

    print("Loading annotations...")
    annotations = pd.read_csv(ANNOTATIONS_PATH)

    all_features = []
    all_labels = []

    print("Starting feature extraction from annotations...")
    for index, row in tqdm(annotations.iterrows(), total=annotations.shape[0]):
        try:
            file_path = os.path.join(SOURCE_AUDIO_DIR, row['file_name'])
            
            audio_segment, sr = librosa.load(
                file_path, 
                sr=SAMPLE_RATE, 
                offset=row['start_time'], 
                duration=row['end_time'] - row['start_time']
            )

            features = extract_features_from_audio(audio_segment, sr)
            
            label = 1 if row['label'] == 'speech' else 0
            num_frames = features.shape[0]
            labels_for_segment = np.full(num_frames, label)
            
            all_features.append(features)
            all_labels.append(labels_for_segment)
        except Exception as e:
            print(f"Error processing {row['file_name']} at time {row['start_time']}: {e}")

    print("Combining features and labels...")
    X = np.concatenate(all_features, axis=0)
    y = np.concatenate(all_labels, axis=0)

    print(f"Feature matrix shape: {X.shape}")
    print(f"Label vector shape: {y.shape}")

    np.save(os.path.join(OUTPUT_DIR, 'features.npy'), X)
    np.save(os.path.join(OUTPUT_DIR, 'labels.npy'), y)

    print(f"Successfully saved features and labels to {OUTPUT_DIR}")

if __name__ == '__main__':
    process_annotations_and_save()
