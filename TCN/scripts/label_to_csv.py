import pandas as pd
import os

# List of your exported label files and original audio/video names
# Make sure the order matches!
# source dir stores the raw manually extracted data using audacity and the audio files
os.chdir('./train_data/source')

label_files_info = {
    'label.txt' : 'audio.wav'
}

all_annotations = []

# Loop through your label files
for txt_file, video_name in label_files_info.items():
    # Read the tab-separated file from Audacity
    # We name the columns as Audacity exports them
    df = pd.read_csv(
        txt_file, 
        sep='\t', 
        header=None, 
        names=['start_time', 'end_time', 'label']
    )
    
    # Add the video_name column
    df['file_name'] = video_name
    
    # Reorder columns to match your desired CSV format
    df = df[['file_name', 'start_time', 'end_time', 'label']]
    
    all_annotations.append(df)

# Combine all dataframes from all files into one
final_df = pd.concat(all_annotations, ignore_index=True)

# Save to the final CSV file
os.chdir('../')
final_df.to_csv('./annotations.csv', index=False)

print("Successfully created annotations.csv!")