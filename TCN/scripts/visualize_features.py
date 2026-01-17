import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

# Configuration
DATA_DIR = 'train_data/'
OUTPUT_DIR = './'

try:
    X = np.load(os.path.join(DATA_DIR, 'features.npy'))
    y = np.load(os.path.join(DATA_DIR, 'labels.npy'))
except FileNotFoundError:
    print("Error: Could not find 'features.npy' or 'labels.npy'.")
    print("Please run the feature extraction script first.")
    exit()

num_samples_to_plot = 5000
if len(X) > num_samples_to_plot:
    print(f"Subsampling data to {num_samples_to_plot} points for plotting...")
    random_indices = np.random.choice(len(X), num_samples_to_plot, replace=False)
    X_sample = X[random_indices]
    y_sample = y[random_indices]
else:
    X_sample = X
    y_sample = y

# apply PCA to reduce from 13 dimensions to 2
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_sample)

# separate class for plotting
speech_features = X_pca[y_sample == 1]
pause_features = X_pca[y_sample == 0]

# Create the scatter plot
print("Generating plot...")
plt.figure(figsize=(10, 8))
plt.scatter(speech_features[:, 0], speech_features[:, 1], 
            label='Speech', alpha=0.5, c='blue', s=10)
plt.scatter(pause_features[:, 0], pause_features[:, 1], 
            label='Pause', alpha=0.5, c='red', s=10)

plt.title('Feature Visualization using PCA')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.legend()
plt.grid(True)
# Save the plot to a file instead of trying to show it
output_path = os.path.join(OUTPUT_DIR, 'feature_visualization.png')
print(f"Saving plot to {output_path}...")
plt.savefig(output_path)
print("Plot saved successfully.")
