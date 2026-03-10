import numpy as np
from scipy.signal import butter, filtfilt

def bandpass_filter(sig, fs=256, low=0.5, high=40):
    b,a = butter(4, [low/(fs/2), high/(fs/2)], btype='band')
    return filtfilt(b,a,sig)

def apply_preprocessing(window, fs=256):
    # window shape: (channels, samples)
    out = []
    for ch in range(window.shape[0]):
        cleaned = bandpass_filter(window[ch], fs=fs, low=0.5, high=40)
        out.append(cleaned)
    return np.array(out)
