# src/pipeline_server.py
import zmq
import time
import numpy as np
from scipy.signal import welch
from bci.preprocess import apply_preprocessing
from bci.features import compute_band_powers
from collections import deque
from collections import Counter
#from tensorflow.keras.models import load_model

SMOOTHING_WINDOW = 5
state_buffer = deque(maxlen=SMOOTHING_WINDOW)

MENTAL_STATES = [
    "Focused",
    "Relaxed",
    "Stressed",
    "Drowsy",
    "Meditative",
    "Overloaded",
    "Idle",
    "Unknown",
]

STATE_ALIAS = {
    "Neutral": "Idle",
    "Alert": "Focused",
    "Deep Sleep": "Idle",
}

# Load trained model
print("Loading trained LSTM model...")
#model = load_model('models/model_lstm.h5')
model = None

# Map numeric labels to human-readable states
label_map = {
    0: "Focused",
    1: "Relaxed",
    2: "Distracted"
    # add more if your model has more classes
}

def infer_mental_state(bands):
    """
    bands: dict of band -> power
    returns: (state, confidence, norm)
    """
    
    confidence = 0.0
    raw_state = "Unknown"

    # Log scale to reduce dominance
    log_bands = {k: np.log10(v + 1e-8) for k, v in bands.items()}

    # Shift to positive
    min_val = min(log_bands.values())
    shifted = {k: v - min_val for k, v in log_bands.items()}

    total = sum(shifted.values()) + 1e-8
    norm = {k: v / total for k, v in shifted.items()}

    # -------- Uncertainty gate --------


    delta = norm["delta"]
    theta = norm["theta"]
    alpha = norm["alpha"]
    beta  = norm["beta"]
    gamma = norm["gamma"]

    # ---------- Decision tree ----------
    if delta > 0.40 and beta < 0.25:
        state = "Idle"
        strength = delta

    elif theta > 0.35 and delta > 0.25:
        state = "Drowsy"
        strength = theta

    elif alpha > 0.30 and theta > 0.28:
        state = "Meditative"
        strength = alpha + theta

    elif alpha > 0.38 and beta < 0.30:
        state = "Relaxed"
        strength = alpha

    elif beta > 0.32 and gamma > 0.22:
        state = "Overloaded"
        strength = beta + gamma

    elif beta > 0.36 and gamma < 0.25:
        state = "Focused"
        strength = beta

    elif gamma > 0.28:
        state = "Stressed"
        strength = gamma

    else:
        state = "Unknown"
        strength = max(delta, theta, alpha, beta, gamma)

    # ---------- STEP 3.3 confidence (single source of truth) ----------
    confidence = min(max((alpha + beta + gamma) / 3, 0.15), 1.0)

    # -------- Uncertainty gate (correct location) --------
    if confidence < 0.20:
        state = "Unknown"

    return state, confidence, norm

# ZeroMQ subscriber
ctx = zmq.Context()


sock = ctx.socket(zmq.SUB)
sock.connect("tcp://localhost:5556")
sock.setsockopt_string(zmq.SUBSCRIBE, '')  # subscribe to all messages

sock_pub = ctx.socket(zmq.PUB)
sock_pub.bind("tcp://*:5557")

# Sequence buffer for LSTM
seq_buffer = []
seq_len = 5

print("Pipeline server started. Listening for data...")

def smooth_state(history):
    counts = Counter(history)

    # If majority is Unknown, keep it
    if counts.get("Unknown", 0) >= len(history) // 2:
        return "Unknown"

    # Downweight weak states
    for weak in ["Unknown", "Idle"]:
        if weak in counts:
            counts[weak] *= 0.5

    return counts.most_common(1)[0][0]

while True:
    msg = sock.recv_pyobj()
    
    seg = np.array(msg['seg'])  # shape: (channels, samples)

    bands = compute_band_powers(seg)

    raw_state, confidence, norm = infer_mental_state(bands)

    print(
        f"[BANDS] δ={norm['delta']:.2f} "
        f"θ={norm['theta']:.2f} "
        f"α={norm['alpha']:.2f} "
        f"β={norm['beta']:.2f} "
        f"γ={norm['gamma']:.2f}"
    )

    # Normalize aliases
    raw_state = STATE_ALIAS.get(raw_state, raw_state)

    # Validate state
    if raw_state not in MENTAL_STATES:
        raw_state = "Unknown"

    # Smooth state
    state_buffer.append(raw_state)
    smoothed_state = smooth_state(list(state_buffer))

    confidence = float(min(max(confidence, 0.0), 1.0))

    output = {
        "state": smoothed_state,
        "confidence": round(float(confidence), 3),
        "raw_state": raw_state,
        "bands": bands,
        "timestamp": time.time()
    }

    sock_pub.send_pyobj(output)
    print(
        f"[RAW] {raw_state:<12} | "
        f"[SMOOTHED] {smoothed_state:<12} | "
        f"confidence={confidence:.2f}"
    )

    # Step 1: Preprocess
#    cleaned = apply_preprocessing(seg)

    # Step 2: Feature extraction
#    feat = band_power_features(cleaned)

#    # Step 3: Maintain rolling sequence buffer
#    seq_buffer.append(feat)
#    if len(seq_buffer) >= seq_len:
#        seq_arr = np.expand_dims(np.array(seq_buffer[-seq_len:]), 0)  # shape: (1, seq_len, feat_dim)

#        # Step 4: Prediction
#        pred = model.predict(seq_arr, verbose=0)
#        label_idx = pred.argmax(axis=1)[0]
#        prob = pred.max()

        # Step 5: Print human-readable prediction
#        state = label_map.get(label_idx, "Unknown")
#        print(f"Predicted State: {state} (Label {label_idx}), Confidence: {prob:.2f}")

