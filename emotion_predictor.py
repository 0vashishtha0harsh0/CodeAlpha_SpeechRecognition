import os
import numpy as np
import pickle
from keras.models import load_model
from feature_extraction import extract_features

# Paths
MODEL_PATH = "speech_emotion_model.h5"
SCALER_PATH = "scaler.pkl"
LABEL_MAP_PATH = "label_map.pkl"
TEST_AUDIO_PATH = "test_audio.wav"

# Check all required files
missing_files = []
for path in [MODEL_PATH, SCALER_PATH, LABEL_MAP_PATH]:
    if not os.path.exists(path):
        missing_files.append(path)

if missing_files:
    print(f"❌ Missing required files: {', '.join(missing_files)}")
    exit()

# Load model and tools
try:
    model = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(LABEL_MAP_PATH, "rb") as f:
        label_to_index = pickle.load(f)
    index_to_label = {idx: label for label, idx in label_to_index.items()}
    print("✅ Model and tools loaded successfully.")
except Exception as e:
    print(f"❌ Error loading model or tools: {str(e)}")
    exit()

# Check test audio
if not os.path.exists(TEST_AUDIO_PATH):
    print(f"❌ Test audio file not found at: {TEST_AUDIO_PATH}")
    exit()

# Feature Extraction
print(f"🎧 Extracting features from: {TEST_AUDIO_PATH}")
features = extract_features(TEST_AUDIO_PATH)

if features is None:
    print("❌ Feature extraction failed.")
    exit()

# Prediction
try:
    scaled = scaler.transform([features])
    reshaped = scaled.reshape(1, scaled.shape[1], 1)

    prediction = model.predict(reshaped)
    predicted_index = np.argmax(prediction)
    predicted_emotion = index_to_label[predicted_index]
    confidence = np.max(prediction)

    print(f"\n🎙️ Predicted Emotion: **{predicted_emotion.upper()}** ({confidence:.2f} confidence)")
except Exception as e:
    print(f"❌ Error during prediction: {str(e)}")
