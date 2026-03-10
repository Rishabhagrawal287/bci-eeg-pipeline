# src/streamer.py
import zmq
import time
import numpy as np

WINDOW_LEN = 260          # ✅ pick ONE fixed size (260 or 256)
SEND_INTERVAL_SEC = 1.0   # 1 window per second

print("Loading synthetic EEG data...")
data = np.load("data/synthetic_eeg.npy")  # expected: (N, channels, samples) OR (N, samples, channels)

# Normalize to shape: (N, channels, samples)
if data.ndim != 3:
    raise ValueError(f"Expected 3D array, got shape={data.shape}")

# If it's (N, samples, channels), transpose to (N, channels, samples)
# Heuristic: EEG typically has small channel count (e.g., 8) and larger samples (256/260)
if data.shape[1] > data.shape[2]:  # likely (N, samples, channels)
    data = np.transpose(data, (0, 2, 1))

N, C, S = data.shape
print(f"Loaded data shape: N={N}, channels={C}, samples={S}")

# Setup ZeroMQ publisher
ctx = zmq.Context()
sock = ctx.socket(zmq.PUB)
sock.bind("tcp://*:5556")  # binds to port 5556

print(f"Streamer started. Sending EEG windows every {SEND_INTERVAL_SEC}s (WINDOW_LEN={WINDOW_LEN})...")

def fix_len(seg: np.ndarray, window_len: int) -> np.ndarray:
    """
    seg: (channels, samples)
    returns (channels, window_len) by cropping or padding with zeros.
    """
    if seg.ndim != 2:
        raise ValueError(f"Expected 2D seg, got {seg.shape}")

    ch, samples = seg.shape

    if samples == window_len:
        return seg
    if samples > window_len:
        return seg[:, :window_len]

    # pad
    pad = np.zeros((ch, window_len - samples), dtype=seg.dtype)
    return np.concatenate([seg, pad], axis=1)

i = 0
while True:
    seg = data[i % N]  # seg shape: (channels, samples)
    seg = fix_len(seg, WINDOW_LEN)

    sock.send_pyobj({"seg": seg.tolist(), "meta": {"index": i, "channels": int(C), "samples": int(WINDOW_LEN)}})
    print(f"Sent window {i} | shape=({seg.shape[0]}, {seg.shape[1]})")
    i += 1
    time.sleep(SEND_INTERVAL_SEC)
