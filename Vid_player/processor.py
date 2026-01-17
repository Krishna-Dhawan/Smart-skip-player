import numpy as np
import librosa
import os
import joblib
import json
from tensorflow import keras
from keras import layers 
from feature_extraction import extract_features_from_audio, SAMPLE_RATE, HOP_SIZE

MODEL_PATH = 'models/tcn_model.keras'
SCALER_PATH = 'models/tcn_scaler.joblib'

# global cache
model = None 
scaler = None

def load_resources():
    global model, scaler
    if model is None:
        trained = keras.models.load_model(MODEL_PATH)
        num_features = trained.input_shape[-1]
        inputs = layers.Input(shape=(None, num_features))
        x = inputs
        for layer in trained.layers[1:]:
            x = layer(x)
        model = keras.Model(inputs = inputs, outputs=x)

    if scaler is None:
        scaler = joblib.load(SCALER_PATH)

def process_video(video_path):
    load_resources()

    # load audio
    try:
        audio, sr = librosa.load(video_path, sr=SAMPLE_RATE)
    except Exception as e:
        print(f"Error loading audio: {e}")
        return False
    
    # extract features and scale
    features = extract_features_from_audio(audio, sr)
    if features.shape[0] == 0: 
        return False

    scaled_features = scaler.transform(features)
    features_batch = np.expand_dims(scaled_features, axis=0)

    # run through model
    probas = model.predict(features_batch, verbose=0)[0, :, 0]
    predictions = (probas > 0.5).astype(int)

    segments = []
    current_label = int(predictions[0])
    start_frame = 0

    for i in range(1, len(predictions)):
        if predictions[i] != current_label:
            end_frame = i
            start_time = librosa.frames_to_time(start_frame, sr=sr, hop_length=HOP_SIZE)
            end_time = librosa.frames_to_time(end_frame, sr=sr, hop_length=HOP_SIZE)
            
            segments.append({
                "start": float(start_time),
                "end": float(end_time),
                "label": "speech" if current_label == 1 else "pause"
            })
            
            current_label = int(predictions[i])
            start_frame = i

    # Add last segment
    start_time = librosa.frames_to_time(start_frame, sr=sr, hop_length=HOP_SIZE)
    end_time = librosa.frames_to_time(len(predictions), sr=sr, hop_length=HOP_SIZE)
    segments.append({
        "start": float(start_time),
        "end": float(end_time),
        "label": "speech" if current_label == 1 else "pause"
    })

    # 5. Save as JSON
    json_path = os.path.splitext(video_path)[0] + ".json"
    with open(json_path, 'w') as f:
        json.dump(segments, f)
    
    return True
