import numpy as np
from scipy.signal import welch

EEG_BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45),
}

def compute_band_powers(window, fs=256):
    """
    window: (channels, samples)
    returns: dict of band -> average log power across channels
    """

    # --- Input validation ---
    if not isinstance(window, np.ndarray):
        raise TypeError("Window must be a NumPy array")

    if window.ndim != 2:
        raise ValueError("Window must have shape (channels, samples)")

    band_powers = {band: [] for band in EEG_BANDS}

    # --- Compute PSD once per channel ---
    for ch in window:
        freqs, psd = welch(ch, fs=fs, nperseg=min(256, len(ch)))

        for band, (low, high) in EEG_BANDS.items():
            mask = (freqs >= low) & (freqs <= high)

            if np.any(mask):
                power = np.mean(psd[mask])
                band_powers[band].append(np.log10(power + 1e-10))
            else:
                band_powers[band].append(0.0)

    # --- Average across channels ---
    for band in band_powers:
        band_powers[band] = float(np.mean(band_powers[band]))

    return band_powers