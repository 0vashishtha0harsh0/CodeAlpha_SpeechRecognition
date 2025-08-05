import tkinter as tk
from tkinter import filedialog, messagebox
import sounddevice as sd
from scipy.io.wavfile import write
import numpy as np

from keras.models import load_model
from feature_extraction import extract_features


import pickle
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)
with open("label_map.pkl", "rb") as f:
    label_to_index = pickle.load(f)
index_to_label = {idx: label for label, idx in label_to_index.items()}


def record_audio():
    fs = 44100  # Sample rate
    seconds = 4  # Duration
    filename = "recorded.wav"
    try:
        status_label.config(text="🎙️ Recording...")
        window.update()
        recording = sd.rec(int(seconds * fs), samplerate=fs, channels=1)
        sd.wait()
        write(filename, fs, recording)
        status_label.config(text="✅ Recording saved")
    except Exception as e:
        messagebox.showerror("Recording Error", str(e))

def predict_emotion(file_path):
    features = extract_features(file_path)
    if features is None:
        return "Error in feature extraction"
    scaled = scaler.transform([features])
    scaled = scaled.reshape(1, scaled.shape[1], 1)
    prediction = model.predict(scaled)
    predicted_index = np.argmax(prediction)
    predicted_emotion = index_to_label[predicted_index]
    return predicted_emotion

def record_and_predict():
    record_audio()
    emotion = predict_emotion("recorded.wav")
    if emotion != "Error":
        result_label.config(text=f"🎭 Emotion: {emotion.upper()}")

def browse_file():
    file_path = filedialog.askopenfilename(filetypes=[("WAV Files", "*.wav")])
    if file_path:
        emotion = predict_emotion(file_path)
        if emotion != "Error":
            result_label.config(text=f"🎭 Emotion: {emotion.upper()}")

# GUI
window = tk.Tk()
window.title("Emotion Recognition from Speech")
window.geometry("400x300")
window.resizable(False, False)
window.configure(bg="#f0f0f0")

title = tk.Label(window, text="🎤 Emotion Detector", font=("Arial", 20, "bold"), bg="#f0f0f0")
title.pack(pady=10)
record_btn = tk.Button(window, text="🎙️ Record & Predict", command=record_and_predict, font=("Arial", 12), width=25, bg="#4caf50", fg="white")
record_btn.pack(pady=10)
browse_btn = tk.Button(window, text="📁 Browse WAV File", command=browse_file, font=("Arial", 12), width=25, bg="#2196f3", fg="white")
browse_btn.pack(pady=10)
result_label = tk.Label(window, text="🎭 Emotion: N/A", font=("Arial", 14), bg="#f0f0f0")
result_label.pack(pady=20)
status_label = tk.Label(window, text="", font=("Arial", 10), fg="gray", bg="#f0f0f0")
status_label.pack()
window.mainloop()
