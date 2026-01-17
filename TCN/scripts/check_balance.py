import numpy as np

# Load your labels file
try:
    y = np.load('train_data/labels.npy')
    
    # Count the occurrences of each class (1 for speech, 0 for pause)
    speech_count = np.sum(y == 1)
    pause_count = np.sum(y == 0)
    total_count = len(y)
    
    if total_count > 0:
        speech_percent = (speech_count / total_count) * 100
        pause_percent = (pause_count / total_count) * 100
        
        print(f"Total frames: {total_count}")
        print("---")
        print(f"Speech frames: {speech_count} ({speech_percent:.2f}%)")
        print(f"Pause frames: {pause_count} ({pause_percent:.2f}%)")
    else:
        print("The labels file is empty.")

except FileNotFoundError:
    print("Error: Could not find 'data/labels.npy'. Make sure you've run the feature extraction script.")