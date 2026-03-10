import time
import streamlit as st
import zmq
import numpy as np
import pandas as pd
import altair as alt
from collections import deque


STATE_MAP = {
    "Focused": 1,
    "Relaxed": 2,
    "Stressed": 3,
    "Drowsy": 4,
    "Meditative": 5,
    "Overloaded": 6,
    "Idle": 7,
    "Unknown": 0,
}

# =========================================================
# Session State Initialization
# =========================================================
if "state_history" not in st.session_state:
    st.session_state.state_history = deque(maxlen=30)

if "latest_prediction" not in st.session_state:
    st.session_state.latest_prediction = ("Unknown", 0.0)

if "band_history" not in st.session_state:
    st.session_state.band_history = deque(maxlen=30)

if "buf" not in st.session_state:
    st.session_state.buf = None
    st.session_state.frames = 0
    st.session_state.window_len = None
    st.session_state.channels = None

if "state_timeline" not in st.session_state:
    st.session_state.state_timeline = deque(maxlen=200)

# =========================================================
# Constants
# =========================================================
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

HISTORY_WINDOWS = 8
Y_MIN, Y_MAX = -8, 8

# =========================================================
# ZeroMQ Setup
# =========================================================
ctx = zmq.Context.instance()

# EEG stream
if "eeg_sock" not in st.session_state:
    eeg_sock = ctx.socket(zmq.SUB)
    eeg_sock.connect("tcp://localhost:5556")
    eeg_sock.setsockopt_string(zmq.SUBSCRIBE, "")
    st.session_state.eeg_sock = eeg_sock

# Prediction stream
if "pred_sock" not in st.session_state:
    pred_sock = ctx.socket(zmq.SUB)
    pred_sock.connect("tcp://localhost:5557")
    pred_sock.setsockopt_string(zmq.SUBSCRIBE, "")
    st.session_state.pred_sock = pred_sock

eeg_sock = st.session_state.eeg_sock
pred_sock = st.session_state.pred_sock

# =========================================================
# Streamlit UI
# =========================================================
st.set_page_config(page_title="BCI Local Demo", layout="wide")
st.title("🧠 Real-Time BCI Dashboard")

run = st.checkbox("Run stream", value=True)
refresh_ms = st.slider("Update interval (ms)", 50, 1000, 150, step=50)

chart_ph = st.empty()
status_ph = st.empty()
pred_ph = st.empty()
band_ph = st.empty()
timeline_ph = st.empty()

# =========================================================
# Helpers
# =========================================================
def ensure_shape(seg_t: np.ndarray, target_len: int) -> np.ndarray:
    n, ch = seg_t.shape
    if n == target_len:
        return seg_t
    if n > target_len:
        return seg_t[:target_len, :]
    pad = np.zeros((target_len - n, ch))
    return np.vstack([seg_t, pad])

def smooth_state(history):
    if not history:
        return "Unknown"
    return max(set(history), key=history.count)

def get_prediction():
    try:
        return pred_sock.recv_pyobj(flags=zmq.NOBLOCK)
    except zmq.Again:
        return None

# =========================================================
# Main Loop
# =========================================================
while run:
    # ---------------- EEG DATA ----------------
    try:
        msg = eeg_sock.recv_pyobj(flags=zmq.NOBLOCK)
    except zmq.Again:
        msg = None

    if msg is not None and "seg" in msg:
        seg = np.array(msg["seg"], dtype=float)  # (channels, samples)
        seg_t = seg.T  # (samples, channels)

        if st.session_state.window_len is None:
            st.session_state.window_len = seg_t.shape[0]
            st.session_state.channels = seg_t.shape[1]
            buffer_len = st.session_state.window_len * HISTORY_WINDOWS
            st.session_state.buf = np.zeros((buffer_len, seg_t.shape[1]))

        seg_t = ensure_shape(seg_t, st.session_state.window_len)

        w = st.session_state.window_len
        st.session_state.buf = np.roll(st.session_state.buf, -w, axis=0)
        st.session_state.buf[-w:, :] = seg_t
        st.session_state.frames += 1

    # ---------------- PREDICTIONS ----------------
    pred = get_prediction()
    if pred is not None:
        raw_state = pred.get("state", "Unknown")
        confidence = float(pred.get("confidence", 0.0))
        bands = pred.get("bands", {})

        if raw_state not in MENTAL_STATES:
            raw_state = "Unknown"

        st.session_state.state_history.append(raw_state)
        st.session_state.latest_prediction = (raw_state, confidence)

        if bands:
            st.session_state.band_history.append(bands)

        st.session_state.state_timeline.append(
            (time.time(), raw_state)
        )

    # ---------------- METRICS ----------------
    smoothed = smooth_state(list(st.session_state.state_history))

    with pred_ph.container():
        st.subheader("🧠 Mental State Inference")
        c1, c2, c3 = st.columns(3)
        c1.metric("Smoothed State", smoothed)
        c2.metric("Confidence", f"{st.session_state.latest_prediction[1]*100:.1f}%")
        c3.metric("Frames Processed", st.session_state.frames)

    # ---------------- BAND POWER CHART ----------------
    with band_ph.container():
        st.subheader("📊 EEG Band Power Distribution")

        if st.session_state.band_history:
            b = st.session_state.band_history[-1]
            band_df = pd.DataFrame({
                "Band": ["Delta", "Theta", "Alpha", "Beta", "Gamma"],
                "Power": [
                    b.get("delta", 0.0),
                    b.get("theta", 0.0),
                    b.get("alpha", 0.0),
                    b.get("beta", 0.0),
                    b.get("gamma", 0.0),
                ],
            })

            band_chart = (
                alt.Chart(band_df)
                .mark_bar()
                .encode(
                    x=alt.X("Band:N", sort=None),
                    y=alt.Y("Power:Q"),
                    color="Band:N"
                )
                .properties(height=250)
            )
            st.altair_chart(band_chart, use_container_width=True)
        else:
            st.info("Waiting for band power data...")


    # ---------------- MENTAL STATE TIMELINE ----------------
    with timeline_ph.container():
        st.subheader("📈 Mental State Timeline")

        if st.session_state.state_timeline:

            # Convert to DataFrame
            timeline_df = pd.DataFrame(
                st.session_state.state_timeline,
                columns=["timestamp", "state"]
            )

            # Convert timestamp to relative time (seconds)
            timeline_df["time_sec"] = (
                timeline_df["timestamp"] - timeline_df["timestamp"].iloc[0]
            )

            # Map state to numeric index
            timeline_df["state_index"] = timeline_df["state"].map(STATE_MAP)

            # Create line chart
            timeline_chart = (
                alt.Chart(timeline_df)
                .mark_line(point=True)
                .encode(
                    x=alt.X("time_sec:Q", title="Time (seconds)"),
                    y=alt.Y(
                        "state_index:Q",
                        title="Mental State",
                        scale=alt.Scale(
                            domain=[0, max(STATE_MAP.values())]
                        )
                    ),
                    tooltip=["time_sec", "state"]
                )
                .properties(height=250)
            )

            st.altair_chart(timeline_chart, use_container_width=True)

        else:
            st.info("Waiting for mental state data...")

    # ---------------- EEG WAVEFORM ----------------
    if st.session_state.buf is None:
        chart_ph.info("Waiting for EEG stream...")
        status_ph.warning("No frames yet.")
    else:
        df = pd.DataFrame(st.session_state.buf).reset_index()
        df_long = df.melt(id_vars="index", var_name="channel", value_name="value")

        chart = (
            alt.Chart(df_long)
            .mark_line()
            .encode(
                x=alt.X("index:Q", title="Sample (rolling)"),
                y=alt.Y("value:Q", scale=alt.Scale(domain=[Y_MIN, Y_MAX])),
                color="channel:N",
            )
            .properties(height=420)
        )

        chart_ph.altair_chart(chart, use_container_width=True)
        status_ph.info(
            f"Streaming EEG | Frames: {st.session_state.frames} | "
            f"Window: {st.session_state.window_len}"
        )

    time.sleep(refresh_ms / 1000.0)

st.info("Stream stopped.")
