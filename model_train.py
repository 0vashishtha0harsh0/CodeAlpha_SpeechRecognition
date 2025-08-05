import os
import numpy as np
import pickle
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from feature_extraction import extract_features

# Emotion normalization across datasets
emotion_labels = {
    'neutral': 'neutral',
    'calm': 'calm',
    'happy': 'happy',
    'happiness': 'happy',
    'sad': 'sad',
    'angry': 'angry',
    'anger': 'angry',
    'fearful': 'fearful',
    'fear': 'fearful',
    'disgust': 'disgust',
    'surprised': 'surprised'
}

# Emotion extraction logic based on dataset filename convention
def get_emotion_from_filename(file, dataset):
    file = os.path.basename(file)
    file = file.lower()

    if dataset == "RAVDESS":
        parts = file.split("-")
        if len(parts) > 2:
            code = parts[2]
            ravdess_map = {
                '01': 'neutral', '02': 'calm', '03': 'happy',
                '04': 'sad', '05': 'angry', '06': 'fearful',
                '07': 'disgust', '08': 'surprised'
            }
            return emotion_labels.get(ravdess_map.get(code))
    elif dataset == "CREMA":
        parts = file.split("_")
        if len(parts) >= 3:
            emo_code = parts[-2]
            crema_map = {
                "SAD": "sad", "ANG": "angry", "DIS": "disgust",
                "FEA": "fearful", "HAP": "happy", "NEU": "neutral"
            }
            return emotion_labels.get(crema_map.get(emo_code.upper()))
    elif dataset == "Hindi":
        emotion_prefix = file.split('_')[0]
        return emotion_labels.get(emotion_prefix)
    return None

# Load all data and verify feature vector consistency
def load_all_data(dataset_dirs):
    X, y = [], []
    skipped = 0
    expected_length = None

    for dataset_name, dataset_path in dataset_dirs.items():
        print(f"\n📁 Loading {dataset_name}...")
        for root, _, files in os.walk(dataset_path):
            for file in files:
                if not file.lower().endswith(".wav"):
                    continue
                file_path = os.path.join(root, file)
                emotion = get_emotion_from_filename(file, dataset_name)
                if emotion is None:
                    print(f"❓ Emotion not recognized for: {file}")
                    skipped += 1
                    continue

                features = extract_features(file_path)
                if features is not None:
                    if expected_length is None:
                        expected_length = len(features)
                        print(f"📏 Feature length detected: {expected_length}")
                    elif len(features) != expected_length:
                        print(f"⚠️ Skipping {file} (length {len(features)} != {expected_length})")
                        skipped += 1
                        continue
                    X.append(features)
                    y.append(emotion)
                else:
                    print(f"⚠️ Feature extraction failed for: {file}")
                    skipped += 1

    print(f"\n🎯 Loaded {len(X)} valid samples, Skipped: {skipped}")
    print(f"🎯 Emotion distribution: {Counter(y)}")
    return np.array(X), np.array(y)

# Dataset folders
dataset_dirs = {
    "RAVDESS": "data/RAVDESS",
    "CREMA": "data/CREMA",
    "Hindi": "data/Hindi"
}

# Load dataset
X, y = load_all_data(dataset_dirs)

# Sanity checks
if X.size == 0:
    raise ValueError("❌ No valid data loaded. Please check dataset paths and feature extraction.")

# Encode labels
emotion_list = sorted(list(set(y)))
label_to_index = {label: idx for idx, label in enumerate(emotion_list)}
y_indices = np.array([label_to_index[label] for label in y])
print("\n🔢 Label to index mapping:", label_to_index)

# Normalize and reshape input
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = X_scaled.reshape(X_scaled.shape[0], X_scaled.shape[1], 1)
y_cat = to_categorical(y_indices)

# Class weights to balance data
class_weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_indices), y=y_indices)
class_weights = dict(enumerate(class_weights))
print("⚖️ Class Weights:", class_weights)

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_cat, test_size=0.2, stratify=y_indices, random_state=42
)

# Build LSTM model
print("\n🧠 Building LSTM model...")
model = Sequential([
    LSTM(256, return_sequences=True, input_shape=(X_scaled.shape[1], 1)),
    Dropout(0.4),
    LSTM(128),
    Dropout(0.3),
    Dense(128, activation='relu'),
    Dropout(0.2),
    Dense(len(emotion_list), activation='softmax')
])
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# Train the model
print("🚂 Training model...")
model.fit(
    X_train, y_train,
    epochs=60,
    batch_size=32,
    validation_data=(X_test, y_test),
    class_weight=class_weights,
    verbose=1
)

# Save the trained model and preprocessing tools
model.save("speech_emotion_model.h5")
print("✅ Model saved as 'speech_emotion_model.h5'")

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("label_map.pkl", "wb") as f:
    pickle.dump(label_to_index, f)
