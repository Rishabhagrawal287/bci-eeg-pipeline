# src/train_model.py

import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Import your own modules
from preprocess import apply_preprocessing
from features import band_power_features

# ========== Step 1: Load Data ==========
print("Loading data...")
X_raw = np.load('data/synthetic_eeg.npy')  # shape: (N, channels, samples)
Y_raw = np.load('data/labels.npy')         # shape: (N,)

print(f"Raw EEG shape: {X_raw.shape}, Labels shape: {Y_raw.shape}")

# ========== Step 2: Preprocess + Feature Extraction ==========
print("Preprocessing & extracting features...")
features = np.array([band_power_features(apply_preprocessing(win)) for win in X_raw])
print(f"Feature matrix shape: {features.shape}")

# ========== Step 3: Baseline ML (Random Forest) ==========
print("\nTraining Random Forest (baseline)...")
le = LabelEncoder()
y_enc = le.fit_transform(Y_raw)

X_train, X_test, y_train, y_test = train_test_split(
    features, y_enc, test_size=0.2, random_state=42
)

clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

acc = clf.score(X_test, y_test)
print(f"Random Forest test accuracy: {acc:.3f}")

# ========== Step 4: LSTM Training ==========
print("\nPreparing sequences for LSTM...")

seq_len = 5  # sequence length = 5 windows
X_seq, y_seq = [], []
for i in range(len(features) - seq_len):
    X_seq.append(features[i:i+seq_len])          # (seq_len, feat_dim)
    y_seq.append(Y_raw[i+seq_len-1])             # label at last window

X_seq = np.array(X_seq)
print(f"Sequence shape for LSTM: {X_seq.shape}")

# Encode labels
y_enc = le.fit_transform(y_seq)
y_cat = to_categorical(y_enc)

# Train/test split
Xtr, Xte, ytr, yte = train_test_split(X_seq, y_cat, test_size=0.2, random_state=42)

# Define LSTM model
model = Sequential([
    LSTM(64, input_shape=(seq_len, X_seq.shape[-1]), return_sequences=False),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dense(y_cat.shape[1], activation='softmax')
])

model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

print("\nTraining LSTM...")
history = model.fit(Xtr, ytr, validation_data=(Xte, yte), epochs=20, batch_size=32)

# Save model
os.makedirs("models", exist_ok=True)
model.save('models/model_lstm.h5')
print("✅ LSTM model saved at models/model_lstm.h5")
