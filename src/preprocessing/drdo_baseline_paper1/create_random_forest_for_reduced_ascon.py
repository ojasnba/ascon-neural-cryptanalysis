# =========================================================
# Imports
# =========================================================
import math
from pathlib import Path
import time
from typing import List

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

import ascon
import gift

# =========================================================
# Configuration
# =========================================================
CIPHER_NAME = "ASCON320"
TRAIN_SAMPLES = 2**16
VALIDATION_SAMPLES = 2**14
NUM_ROUNDS = 4
BIT_SIZE = 40

# =========================================================
# Hyperparameters
# =========================================================
N_ESTIMATORS = 300
MAX_DEPTH = None
MIN_SAMPLES_LEAF = 1
MIN_SAMPLES_SPLIT = 2
MAX_FEATURES = "sqrt"
RANDOM_STATE = 42
N_JOBS = -1

# =========================================================
# Paths Configuration
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "saved_models_rf"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR = BASE_DIR / "rf_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# Cipher Configuration
# =========================================================
if CIPHER_NAME == "ASCON320":
    BLOCK_SIZE = 320
    INPUT_DIFF = [
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000001,
    ]
elif CIPHER_NAME == "GIFT128":
    BLOCK_SIZE = 128
    INPUT_DIFF = [
        0x0000000000000000,
        0x0000000000000001,
    ]
else:
    raise ValueError(f"Unsupported cipher: {CIPHER_NAME}")

MODEL_PATH = MODEL_DIR / f"rf_{CIPHER_NAME.lower()}.pkl"


# =========================================================
# Training Function
# =========================================================
def train(
    n: int = TRAIN_SAMPLES,
    m: int = VALIDATION_SAMPLES,
    num_rounds: int = NUM_ROUNDS,
    bit_size: int = BIT_SIZE,
    input_diff: List[int] = INPUT_DIFF,
) -> None:
    """Train a Random Forest classifier on differential features of a block cipher."""
    start_time = time.time()

    print("=" * 60)
    print("Random Forest Training")
    print("=" * 60)
    print(f"Cipher         : {CIPHER_NAME}")
    print(f"Rounds         : {num_rounds}")
    print(f"Bit Size       : {bit_size}")
    print(f"Train Size     : {n:,}")
    print(f"Valid Size     : {m:,}")
    print("=" * 60)

    # Select cipher module
    if CIPHER_NAME == "GIFT128":
        cipher = gift
    elif CIPHER_NAME == "ASCON320":
        cipher = ascon
    else:
        raise ValueError(f"Unsupported cipher: {CIPHER_NAME}")

    # Set input difference
    cipher.diff_arr = input_diff

    # Generate training and validation data
    print("Generating training data...")
    X, Y = cipher.make_td_diff(n, 1, num_rounds)

    print("Generating validation data...")
    X_eval, Y_eval = cipher.make_td_diff(m, 1, num_rounds)

    # Dataset distribution statistics
    print("\n[Data Statistics]")
    print(f"Training label distribution   : {np.bincount(Y)}")
    print(f"Validation label distribution : {np.bincount(Y_eval)}")

    # ---------------------------------------------------------
    # Use the same 40-bit slice as the paper
    # ---------------------------------------------------------
    if CIPHER_NAME == "ASCON320" and bit_size == 40:
        blocks = 8
        k = 7

        start = BLOCK_SIZE * k // blocks
        end = BLOCK_SIZE * (k + 1) // blocks

        X = X[:, start:end]
        X_eval = X_eval[:, start:end]

    print(f"\nSliced Training Data Shape   : {X.shape}")
    print(f"Sliced Validation Data Shape : {X_eval.shape}\n")

    # ---------------------------------------------------------
    # Random Forest Setup & Training
    # ---------------------------------------------------------
    rf = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        min_samples_split=MIN_SAMPLES_SPLIT,
        max_features=MAX_FEATURES,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    )

    print("Training Random Forest...")
    rf.fit(X, Y)
    print("Training complete!")

    # Evaluation
    pred = rf.predict(X_eval)
    acc = accuracy_score(Y_eval, pred)
    print(f"\nValidation Accuracy: {acc:.4f}")

    # Save model binary
    joblib.dump(rf, MODEL_PATH)
    print(f"Saved model to : {MODEL_PATH}")

    # Save experiment metrics and metadata
    elapsed_time = time.time() - start_time
    metrics_file = RESULT_DIR / "training_metrics.txt"

    with open(metrics_file, "w") as f:
        f.write("=========================================================\n")
        f.write("Random Forest Training Metrics\n")
        f.write("=========================================================\n")
        f.write(f"Cipher               : {CIPHER_NAME}\n")
        f.write(f"Rounds               : {num_rounds}\n")
        f.write(f"Bit Size             : {bit_size}\n")
        f.write(f"Train Samples        : {n}\n")
        f.write(f"Validation Samples   : {m}\n")
        f.write(f"Validation Accuracy  : {acc:.6f}\n")
        f.write(f"Execution Time       : {elapsed_time:.2f} seconds\n")
        f.write("---------------------------------------------------------\n")
        f.write("Hyperparameters:\n")
        f.write(f"  N_ESTIMATORS       : {N_ESTIMATORS}\n")
        f.write(f"  MAX_DEPTH          : {MAX_DEPTH}\n")
        f.write(f"  MIN_SAMPLES_LEAF    : {MIN_SAMPLES_LEAF}\n")
        f.write(f"  MIN_SAMPLES_SPLIT   : {MIN_SAMPLES_SPLIT}\n")
        f.write(f"  MAX_FEATURES       : {MAX_FEATURES}\n")
        f.write(f"  RANDOM_STATE       : {RANDOM_STATE}\n")
        f.write("=========================================================\n")

    print(f"Saved metrics to: {metrics_file}")
    print(f"Total Execution Time: {elapsed_time:.2f} seconds")


# =========================================================
# Main Execution
# =========================================================
if __name__ == "__main__":
    train(
        n=TRAIN_SAMPLES,
        m=VALIDATION_SAMPLES,
        num_rounds=NUM_ROUNDS,
        bit_size=BIT_SIZE,
        input_diff=INPUT_DIFF,
    )