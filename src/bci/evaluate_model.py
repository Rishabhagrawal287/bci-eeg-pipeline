import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report, confusion_matrix

# Load trained LSTM model
model = load_model('models/model_lstm.h5')

# Load your test dataset
# X_test: shape (num_samples, seq_len, feat_dim)
# y_test: one-hot encoded labels
X_test = np.load('data/X_test.npy')
y_test = np.load('data/y_test.npy')

# Evaluate model
loss, accuracy = model.evaluate(X_test, y_test, batch_size=32)
print(f"Test Loss: {loss:.4f}, Test Accuracy: {accuracy:.4f}")

# Optional: get predicted labels for detailed metrics
y_pred = model.predict(X_test)
y_pred_labels = y_pred.argmax(axis=1)
y_true_labels = y_test.argmax(axis=1)

print("Classification Report:")
print(classification_report(y_true_labels, y_pred_labels))

print("Confusion Matrix:")
print(confusion_matrix(y_true_labels, y_pred_labels))
