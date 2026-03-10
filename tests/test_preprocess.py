import numpy as np
from bci.preprocess import apply_preprocessing

X = np.load('data/synthetic_eeg.npy')
window = X[0]   # first segment
cleaned = apply_preprocessing(window)

print("Before:", window.shape, "After:", cleaned.shape)
