import numpy as np

# Load synthetic EEG
eeg_data = np.load("data/synthetic_eeg.npy")
print("EEG shape:", eeg_data.shape)

# Load labels
labels = np.load("data/labels.npy")
print("Labels shape:", labels.shape)
print("First 10 labels:", labels[:10])