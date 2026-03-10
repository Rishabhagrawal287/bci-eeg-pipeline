import numpy as np
from bci.features import compute_band_powers

def test_band_power_features():
    # Simulate 8 EEG channels with 256 samples (1 second at 256 Hz)
    dummy_window = np.random.randn(8, 256)

    # Compute band powers
    band_powers = compute_band_powers(dummy_window)

    print("Band powers:", band_powers)

    # Basic validation
    assert isinstance(band_powers, dict)
    assert "delta" in band_powers
    assert "theta" in band_powers
    assert "alpha" in band_powers
    assert "beta" in band_powers
    assert "gamma" in band_powers


if __name__ == "__main__":
    test_band_power_features()