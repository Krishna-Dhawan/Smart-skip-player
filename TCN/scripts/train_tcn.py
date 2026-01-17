import tensorflow as tf 
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import time
import os
import re
import glob # to match file names
from sklearn.model_selection import train_test_split

PROCESSED_DIR = './train_data/processed_sequences/'
MODEL_OUTPUT_DIR = './models/'
os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)

feature_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_features.npy")))
label_files = sorted(glob.glob(os.path.join(PROCESSED_DIR, "*_labels.npy")))

if not feature_files:
    print("no pre-processed files found.")
    exit()

# set aside one file for validation
train_feature_files = feature_files[:-1]
train_label_files = label_files[:-1]
val_feature_files = feature_files[-1:]
val_label_files = label_files[-1:]

print(f"Found {len(train_feature_files)} training files and {len(val_feature_files)} validation files.")

# Hyd=perparameters
SEQUENCE_LENGTH = 256 # no. frames to look at once
BATCH_SIZE = 32
NUM_FEATURES = 16 # 13 MFCC + 1R RMS + 1 ZCR + 1 Spec. centroid
EPOCHS = 10

# create tf.data.Dataset generator
def data_generator(feature_paths, label_paths):
    for f_path, l_path in zip(feature_paths, label_paths):
        features = np.load(f_path)
        labels = np.load(l_path)

        # chop file into fixed length sequences
        for i in range(0, len(features) - SEQUENCE_LENGTH, SEQUENCE_LENGTH):
            seq_features = features[i : i + SEQUENCE_LENGTH]
            seq_labels = labels[i : i + SEQUENCE_LENGTH]

            yield seq_features, np.expand_dims(seq_labels, axis=-1)

# create datasets
output_signature = (
    tf.TensorSpec(shape=(SEQUENCE_LENGTH, NUM_FEATURES), dtype=tf.float32),
    tf.TensorSpec(shape=(SEQUENCE_LENGTH, 1), dtype=tf.int32)
)

train_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(train_feature_files, train_label_files),
    output_signature=output_signature
)
train_dataset = train_dataset.shuffle(1000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

val_dataset = tf.data.Dataset.from_generator(
    lambda: data_generator(val_feature_files, val_label_files),
    output_signature=output_signature
)
val_dataset = val_dataset.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

print("Building TCN...")

inputs = layers.Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES))

x = inputs
dilation_rates = [1, 2, 4, 8]
for rate in dilation_rates:
    x = layers.Conv1D(
        filters=64,
        kernel_size=3,
        padding='same', # causal padding not needed
        dilation_rate=rate,
        activation='relu'
    )(x)
    x = layers.LayerNormalization()(x) # helps stabilize training

# 1x1 convolution for the final output layer
outputs = layers.Conv1D(
    filters=1,
    kernel_size=1,
    activation='sigmoid'
)(x)

model = keras.Model(inputs=inputs, outputs=outputs)
model.summary()

# Compile the model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Starting training...")
training_start_time = time.time()
model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset
)

def make_filename():
    existing_files = os.listdir(MODEL_OUTPUT_DIR)
    pattern = re.compile(r"^tcn_model_(\d+)(?:\.\w+)?$")
    numbers = []
    for f in existing_files:
        match = pattern.match(f)
        if match:
            numbers.append(int(match.group(1)))
    ma = max(numbers) if numbers else 0
    new_fname = f"tcn_model_{ma + 1}.keras"
    filepath = os.path.join(MODEL_OUTPUT_DIR, new_fname)
    return filepath

model_filename = make_filename()
print(f"Training complete in {time.time() - training_start_time}. Saving model...")
model.save(model_filename)
print(f"Model saved as {model_filename}")
