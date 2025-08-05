import librosa
import numpy as np

# Set the desired output feature vector length
FIXED_FEATURE_LENGTH = 180

def extract_features(file_path, use_mfcc=True, use_chroma=True, use_mel=True):
    try:
        # Load audio file
        X, sample_rate = librosa.load(file_path, res_type='kaiser_fast')
        if X.size == 0:
            print(f"⚠️ Skipped: Empty audio file -> {file_path}")
            return None

        features = []

        # Short-time Fourier transform (for chroma)
        stft = np.abs(librosa.stft(X)) if use_chroma else None

        # Extract MFCCs
        if use_mfcc:
            mfccs = librosa.feature.mfcc(y=X, sr=sample_rate, n_mfcc=60)
            if mfccs.shape[1] == 0:
                print(f"⚠️ Skipped: Empty MFCCs -> {file_path}")
                return None
            features.append(np.mean(mfccs.T, axis=0))

        # Extract Chroma
        if use_chroma:
            chroma = librosa.feature.chroma_stft(S=stft, sr=sample_rate)
            if chroma.shape[1] == 0:
                print(f"⚠️ Skipped: Empty Chroma -> {file_path}")
                return None
            features.append(np.mean(chroma.T, axis=0))

        # Extract Mel spectrogram
        if use_mel:
            mel = librosa.feature.melspectrogram(y=X, sr=sample_rate)
            if mel.shape[1] == 0:
                print(f"⚠️ Skipped: Empty Mel -> {file_path}")
                return None
            features.append(np.mean(mel.T, axis=0))

        # Combine all features
        final_vector = np.hstack(features)

        # Fix feature vector size
        if final_vector.size < FIXED_FEATURE_LENGTH:
            pad = np.zeros(FIXED_FEATURE_LENGTH - final_vector.size)
            final_vector = np.hstack((final_vector, pad))
        elif final_vector.size > FIXED_FEATURE_LENGTH:
            final_vector = final_vector[:FIXED_FEATURE_LENGTH]

        return final_vector

    except Exception as e:
        print(f"❌ Error processing {file_path}: {e}")
        return None
