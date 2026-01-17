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

