import numpy as np
import pandas as pd
import os
import time
import joblib

print("Current working directory:")
print(os.getcwd())
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from pathlib import Path

# ===============================
# Configuration
# ===============================
DATASET = "1k"          # Options: 1k, 10k, 100k, 1M

BASE_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    BASE_DIR /
    "datasets for amrita paper" /
    "cc" /
    DATASET
)

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MODELS_DIR = BASE_DIR / "models" / "xgboost"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / f"xgboost_{DATASET}.json"
METRICS_PATH = RESULTS_DIR / f"xgboost_{DATASET}_metrics.txt"

N_ESTIMATORS = 100

MAX_DEPTH = 6

LEARNING_RATE = 0.1
RANDOM_STATE = 42
N_JOBS = -1


print("=" * 60)
print("XGBoost Distinguisher")
print("=" * 60)
print(f"Dataset : {DATASET}")
print(f"Path    : {DATASET_DIR}")
print(f"Exists  : {DATASET_DIR.exists()}")
print("=" * 60)

def train_xgboost():

    start_time = time.time()
    # Load dataset
    dataset_path = DATASET_DIR / "CCdataset-new-4.csv"
    label_path = DATASET_DIR / "CClabel-new-4.csv"

    print("Dataset path:", os.path.abspath(dataset_path))
    print("Exists:", os.path.exists(dataset_path))

    X = pd.read_csv(
        dataset_path,
        header=None,
        dtype=str
    )

    Y = pd.read_csv(
        label_path,
        header=None
    )

    print("Raw X shape:", X.shape)
    print("Raw Y shape:", Y.shape)
    print("First sample length:", len(X.iloc[0, 0]))
    print("First 20 bits:", X.iloc[0, 0][:20])
    
    if X.shape[1] == 1:
        X = np.array(
            [[int(bit) for bit in sample] for sample in X.iloc[:, 0]],
            dtype=np.uint8
        )
    else:
        X = X.astype(np.uint8).to_numpy()

    Y = np.array(Y, dtype=np.uint8).ravel()

    print("Converted X shape:", X.shape)
    print("Converted Y shape:", Y.shape)
    print("X dtype:", X.dtype)
    print("Unique labels:", np.unique(Y))
    print("Zeros:", np.sum(Y == 0))
    print("Ones :", np.sum(Y == 1))
    
    X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=Y
    )

    print("Training samples:", X_train.shape)
    print("Testing samples :", X_test.shape)

    print("Training zeros:", np.sum(Y_train == 0))
    print("Training ones :", np.sum(Y_train == 1))
    print("Testing zeros :", np.sum(Y_test == 0))
    print("Testing ones  :", np.sum(Y_test == 1))
    print("\nCreating XGBoost...")

    model = XGBClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    learning_rate=LEARNING_RATE,
    random_state=RANDOM_STATE,
    n_jobs=N_JOBS,
    eval_metric="logloss"
    )

    print("Training XGBoost...")

    train_start = time.time()

    model.fit(X_train, Y_train)

    train_time = time.time() - train_start

    print(f"Training completed in {train_time:.2f} seconds")
    print("\nEvaluating model...")

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(Y_train, train_pred)
    test_acc = accuracy_score(Y_test, test_pred)

    print(f"Training Accuracy  : {train_acc:.4f}")
    print(f"Testing Accuracy   : {test_acc:.4f}")

    print("\nConfusion Matrix")
    print(confusion_matrix(Y_test, test_pred))

    print("\nClassification Report")
    print(classification_report(Y_test, test_pred))


    runtime = time.time() - start_time

    model.save_model(MODEL_PATH)

    print("Model saved.")

    with open(METRICS_PATH, "w") as f:
        f.write(f"Runtime (hours): {runtime/3600:.2f}\n")
        f.write(f"Training Accuracy: {train_acc:.6f}\n")
        f.write(f"Testing Accuracy: {test_acc:.6f}\n")
        f.write(f"Training Samples: {X_train.shape[0]}\n")
        f.write(f"Testing Samples: {X_test.shape[0]}\n")
        f.write(f"Features: {X.shape[1]}\n")
        f.write(f"Trees: {N_ESTIMATORS}\n")
        f.write(f"Random State: {RANDOM_STATE}\n")

        f.write("\nConfusion Matrix:\n")
        f.write(np.array2string(confusion_matrix(Y_test, test_pred)))
        f.write("\n\nClassification Report:\n")
        f.write(classification_report(Y_test, test_pred))
        f.write(f"Dataset: {DATASET}\n")
        f.write(f"Trees: {N_ESTIMATORS}\n")
        f.write(f"Max Depth: {MAX_DEPTH}\n")
        f.write(f"Learning Rate: {LEARNING_RATE}\n")
        f.write(f"Random State: {RANDOM_STATE}\n")

    print(f"Metrics saved to {METRICS_PATH}")
    
    # Metrics already written above
    
    print(model.get_params())

if __name__ == "__main__":
    train_xgboost()

    print(f"\nMetrics saved to: {METRICS_PATH}")