import numpy as np
import sounddevice as sd
import wavio
import pickle
import os
from feature_extraction import extract_features
from keras.models import load_model

# Constants
DURATION = 3  # seconds
FS = 44100
FILENAME = "recorded.wav"

# Load trained model and tools
model = load_model("speech_emotion_model.h5")

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

with open("label_map.pkl", "rb") as f:
    label_map = pickle.load(f)

index_to_label = {v: k for k, v in label_map.items()}

# Function to record voice using microphone
def record_voice():
    print("\n🎙️ Recording for 3 seconds...")
    try:
        recording = sd.rec(int(DURATION * FS), samplerate=FS, channels=1)
        sd.wait()
        wavio.write(FILENAME, recording, FS, sampwidth=2)
        print("✅ Recording saved as 'recorded.wav'")
        return FILENAME
    except Exception as e:
        print(f"❌ Error recording audio: {e}")
        return None

# Predict emotion from a given .wav file
def predict_emotion(audio_path):
    if not os.path.exists(audio_path):
        print("❌ Audio file not found!")
        return
    features = extract_features(audio_path)
    if features is None:
        print("❌ Could not extract features. Try again.")
        return
    try:
        features_scaled = scaler.transform([features])
        features_scaled = features_scaled.reshape(1, features_scaled.shape[1], 1)
        prediction = model.predict(features_scaled, verbose=0)
        emotion_index = np.argmax(prediction)
        emotion = index_to_label.get(emotion_index, "Unknown")
        confidence = prediction[0][emotion_index] * 100
        print(f"🧠 Predicted Emotion: {emotion} ({confidence:.2f}%)")
    except Exception as e:
        print(f"❌ Prediction error: {e}")

# Main app loop
if __name__ == "__main__":
    while True:
        print("\n🎧 Emotion Recognition Options:")
        print("1. Record live voice and predict emotion")
        print("2. Enter path to an existing audio (.wav) file")
        print("3. Exit")

        choice = input("👉 Enter your choice (1/2/3): ").strip()

        if choice == "1":
            file_path = record_voice()
            if file_path:
                predict_emotion(file_path)
        elif choice == "2":
            path = input("📁 Enter full path to the .wav file: ").strip()
            predict_emotion(path)
        elif choice == "3":
            print("👋 Exiting. Goodbye!")
            break
        else:
            print("⚠️ Invalid choice. Please enter 1, 2, or 3.")
