import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix # <-- Added confusion_matrix
import joblib
import time
import os
import re

# Configuration
DATA_DIR = '../train_data/'
MODEL_OUTPUT_DIR = '../models/'

def make_filename():
    existing_files = os.listdir(MODEL_OUTPUT_DIR)
    pattern = re.compile(r"^random_forest_(\d+)(?:\.\w+)?$")
    numbers = []
    for f in existing_files:
        match = pattern.match(f)
        if match:
            numbers.append(int(match.group(1)))
    ma = max(numbers) if numbers else 0
    new_fname = f"random_forest_{ma + 1}.joblib"
    filepath = os.path.join(MODEL_OUTPUT_DIR, new_fname)
    return filepath

# 1. load features and labels
print("Loading features and labels...")
X = np.load(os.path.join(DATA_DIR, 'features.npy'))
y = np.load(os.path.join(DATA_DIR, 'labels.npy'))
print(f"loaded {X.shape[0]} frames of data")

# 2. spit data into train and test
print("splitting data into train and test... ")
# test_size=0.2 means 20% test, 80% train
# stratify=y ensures proportion of speech:pause is same in both
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)
print(f"Training set size: {X_train.shape[0]} frames")
print(f"Testing set size: {X_test.shape[0]} frames")

# Scale the features
print("Scaling Features...")
scaler = StandardScaler()
# fit the scaler only on training data
X_train_scaled = scaler.fit_transform(X_train)
# transform test data using fitted scaler
X_test_scaled = scaler.transform(X_test)

# 3. Choose and instantiate the model
print("Initializing the Random Forest model...")
# n_estimators is no. trees in forest
# n_jobs=-1 uses all available CPU cores
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')

# 4. Train the model
print("Training the model... (This might take a few minutes)")
st = time.time()
model.fit(X_train_scaled, y_train)
print(f"Model training completed in t={(time.time() - st):.3f}sec")

model_filename = make_filename()
print(f"saving model to {model_filename}")
joblib.dump(model, model_filename)

scaler_filename = os.path.join(MODEL_OUTPUT_DIR, 'scaler.joblib')
print(f"Saving scaler to {scaler_filename}...")
joblib.dump(scaler, scaler_filename)
print("Model and scaler saved successfully.")


# --- MODIFIED EVALUATION SECTION ---
print("\n--- In-depth Evaluation ---")
# Get the final predictions
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")

# Get the prediction probabilities
y_probas = model.predict_proba(X_test_scaled)

# Let's inspect the probabilities for the 'pause' class (class 0)
probas_for_pause = y_probas[:, 0]

print(f"\nProbability analysis for 'pause' class (class 0):")
print(f"  Min probability for a frame to be a pause: {probas_for_pause.min():.4f}")
print(f"  Max probability for a frame to be a pause: {probas_for_pause.max():.4f}")
print(f"  Mean probability for a frame to be a pause: {probas_for_pause.mean():.4f}")

print("\nConfusion Matrix:")
# Rows are true labels, columns are predicted labels.
# [[True Negatives (correctly predicted pause), False Positives (incorrectly predicted speech)]
#  [False Negatives (incorrectly predicted pause), True Positives (correctly predicted speech)]]
cm = confusion_matrix(y_test, y_pred)
print(cm)