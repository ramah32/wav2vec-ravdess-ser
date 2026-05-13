import os
import librosa
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

def extract_mfcc(path, n_mfcc=40):
    audio, sr = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=n_mfcc)
    mfcc_mean = np.mean(mfcc.T, axis=0)
    return mfcc_mean

def run_baseline(data_dir):
    """
    Train and evaluate a traditional ML baseline (MFCC + SVM).
    """
    print("\n--- Running Baseline Model (MFCC + SVM) ---")
    emotion_map = {
        "01": 0, "02": 1, "03": 2, "04": 3,
        "05": 4, "06": 5, "07": 6, "08": 7
    }

    X = []
    y = []

    actors = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    for actor in actors:
        actor_path = os.path.join(data_dir, actor)
        for file in os.listdir(actor_path):
            if file.endswith(".wav"):
                path = os.path.join(actor_path, file)
                emotion = file.split("-")[2]
                label = emotion_map[emotion]
                
                features = extract_mfcc(path)
                X.append(features)
                y.append(label)

    X, y = np.array(X), np.array(y)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf = SVC(kernel='rbf', probability=True)
    clf.fit(X_train, y_train)
    
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"Baseline SVM Accuracy: {acc:.4f}")
    return acc, y_test, y_pred
