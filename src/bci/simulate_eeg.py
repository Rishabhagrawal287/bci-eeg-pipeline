# File: src/simulate_eeg.py

import numpy as np
import zmq
import time
import random

def make_segment(fs=256, duration=1.0, label='focused'):
    t = np.linspace(0, duration, int(fs*duration), endpoint=False)

    if label == 'focused':
        sig = 5*np.sin(2*np.pi*20*t) + 1*np.sin(2*np.pi*10*t)
    elif label == 'relaxed':
        sig = 4*np.sin(2*np.pi*10*t) + 0.5*np.sin(2*np.pi*5*t)
    elif label == 'drowsy':
        sig = 3*np.sin(2*np.pi*6*t) + 0.3*np.sin(2*np.pi*1.5*t)
    else:
        sig = 2*np.sin(2*np.pi*15*t)

    channels = []
    for _ in range(8):
        noise = 0.5 * np.random.randn(len(t))
        channels.append(sig + noise)

    return np.stack(channels)  # shape (8, samples)


if __name__ == "__main__":
    print("Starting EEG Stream...")

    # ZMQ setup
    context = zmq.Context()
    socket = context.socket(zmq.PUB)
    socket.bind("tcp://*:5556")

    labels = ['focused', 'relaxed', 'drowsy']

    time.sleep(1)  # allow subscribers to connect

    while True:
        label = random.choice(labels)
        seg = make_segment(label=label)

        msg = {
            "seg": seg,
            "fs": 256,
            "label": label
        }

        socket.send_pyobj(msg)

        print(f"Streaming segment | State: {label}")

        time.sleep(1)  # simulate real-time window