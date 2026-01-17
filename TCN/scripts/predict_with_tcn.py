import tensorflow as tf
from tensorflow import keras 
from tensorflow.keras import layers 
import numpy as np
import librosa
import os
import glob 
import argparse 
from tqdm import tqdm

FRAME_SIZE = 2048
HOP_SIZE = 512
SAMPLE_RATE = 16000 
NUM_FEATURES = 16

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

MODEL_PATH = './models/tcn_model_3.keras'
LABEL_MAP = {0: 'pause', 1:'speech'}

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

def build_prediction_model(trained_model_path):
    """
    Loads the trained model and creates a new model with a flexible
    input shape (None, NUM_FEATURES) for inference.
    """
    print("Loading trained TCN model weights...")
    trained_model = keras.models.load_model(trained_model_path)

    num_features = trained_model.input_shape[-1]

    # build new model with same layers but flexible iput shape 
    inputs = layers.Input(shape=(None, num_features), name="inference_input")

    # reapply to all layers from trained model
    x = inputs
    for layer in trained_model.layers[1:]:
        x = layer(x)

    prediction_model = keras.Model(inputs=inputs, outputs=x)
    print("Prediction model built successfully")
    return prediction_model

def predict_and_generate_labels(audio_path, model):
    """
    Generates Audacity labels for an audio file
    """
    print(f"\nProcessing: {os.path.basename(audio_path)}")
    try:
        audio, sr = librosa.load(audio_path, sr=SAMPLE_RATE)
    except Exception as e:
        print(f"  Error loading audio file: {e}")
        return

    # Extract features
    print("  Extracting features...")
    features = extract_features_from_audio(audio, sr)

    if features.shape[0] == 0:
        print("  No features extracted, skipping.")
        return
    
    # add a 'batch' dimension, shape becomes (1, num_frames, num_features)
    features_batch = np.expand_dims(features, axis=0)

    # predict
    print("Predicting with TCN...")
    probas_batch = model.predict(features_batch, verbose=0)

    # remove extra dimensions 
    probas = probas_batch[0, :, 0]

    # convert probabilities to class labels
    predictions = (probas > 0.5).astype(int)

    # convert fram predictions to time-based segments
    print("converting predictions to time segments...")
    segments = []
    current_label = predictions[0]
    segment_start_frame = 0

    for i in range(1, len(predictions)):
        if predictions[i] != current_label:
            start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=HOP_SIZE)
            end_time = librosa.frames_to_time(i, sr=sr, hop_length=HOP_SIZE)
            segments.append({'start': start_time, 'end': end_time, 'label': LABEL_MAP[current_label]})
            current_label = predictions[i]
            segment_start_frame = i
    
    start_time = librosa.frames_to_time(segment_start_frame, sr=sr, hop_length=HOP_SIZE)
    end_time = librosa.frames_to_time(len(predictions), sr=sr, hop_length=HOP_SIZE)
    segments.append({'start': start_time, 'end': end_time, 'label': LABEL_MAP[current_label]})

    # merge labels
    final_segments = merge_consecutive_labels(segments)

    # Write to an Audacity-compatible label file
    output_filename = os.path.splitext(os.path.basename(audio_path))[0] + "_labels.txt"
    output_path = os.path.join(os.path.dirname(audio_path), output_filename)
    
    print(f"  Saving {len(final_segments)} final segments to {output_path}")
    with open(output_path, 'w') as f:
        for seg in final_segments:
            f.write(f"{seg['start']:.6f}\t{seg['end']:.6f}\t{seg['label']}\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Generate Audacity labels for all WAV files in a directory using the TCN model.")
    parser.add_argument("audio_directory", help="Path to the directory containing WAV files.")
    
    args = parser.parse_args()
    
    if not os.path.isdir(args.audio_directory):
        print(f"Error: Directory not found at {args.audio_directory}")
        exit()

    # Build the special prediction model
    try:
        prediction_model = build_prediction_model(MODEL_PATH)
    except Exception as e:
        print(f"Fatal error loading model: {e}")
        print("Make sure 'tcn_model.keras' is in the 'models' directory.")
        exit()

    # Find all .wav files in the specified directory
    wav_files = sorted(glob.glob(os.path.join(args.audio_directory, '*.wav')))
    
    if not wav_files:
        print(f"No .wav files found in {args.audio_directory}.")
        exit()
        
    print(f"Found {len(wav_files)} WAV files to process.")
    
    # Process each file
    for filename in wav_files:
        predict_and_generate_labels(filename, prediction_model)
        
    print("\nBatch processing complete!")
            
