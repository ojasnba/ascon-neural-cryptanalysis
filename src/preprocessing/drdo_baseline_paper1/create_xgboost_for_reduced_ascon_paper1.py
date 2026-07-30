# =========================================================
# Imports
# =========================================================
import math
from pathlib import Path
import time
from typing import List

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from xgboost import XGBClassifier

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
# XGBoost Hyperparameters
# =========================================================
N_ESTIMATORS = 100
MAX_DEPTH = 6
LEARNING_RATE = 0.1
SUBSAMPLE = 1.0
COLSAMPLE_BYTREE = 1.0

RANDOM_STATE = 42
N_JOBS = -1

# =========================================================
# Paths Configuration
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "saved_models_xgb"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RESULT_DIR = BASE_DIR / "xgb_results"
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

MODEL_PATH = MODEL_DIR / f"xgb_{CIPHER_NAME.lower()}.pkl"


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
    """Train an XGBoost classifier on differential features of a block cipher."""
    script_start = time.time()

    print("=" * 60)
    print("XGBoost Training")
    print("=" * 60)
    print(f"Cipher      : {CIPHER_NAME}")
    print(f"Rounds      : {num_rounds}")
    print(f"Bit Size    : {bit_size}")
    print(f"Train Size  : {n:,}")
    print(f"Valid Size  : {m:,}")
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
    print("Training labels   :", np.bincount(Y))
    print("Validation labels :", np.bincount(Y_eval))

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
    # XGBoost Setup & Training
    # ---------------------------------------------------------
    xgb = XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=SUBSAMPLE,
        colsample_bytree=COLSAMPLE_BYTREE,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
        verbosity=0,
    )

    print("Training XGBoost...")
    train_start_time = time.perf_counter()

    xgb.fit(X, Y)

    train_end_time = time.perf_counter()
    train_duration = train_end_time - train_start_time

    print("Training complete!")
    print(f"Training Time: {train_duration:.2f} seconds")

    # Evaluation
    pred = xgb.predict(X_eval)
    acc = accuracy_score(Y_eval, pred)
    print(f"Validation Accuracy: {acc:.4f}\n")

    # Save model binary
    joblib.dump(xgb, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")

    # Save training metrics and parameters to disk
    total_runtime = time.time() - script_start
    metrics_file = RESULT_DIR / "training_metrics.txt"

    with open(metrics_file, "w") as f:
        f.write("=========================================================\n")
        f.write("XGBoost Training Metrics\n")
        f.write("=========================================================\n")
        f.write(f"Cipher               : {CIPHER_NAME}\n")
        f.write(f"Rounds               : {num_rounds}\n")
        f.write(f"Bit Size             : {bit_size}\n")
        f.write(f"Training Samples     : {n}\n")
        f.write(f"Validation Samples   : {m}\n")
        f.write(f"Validation Accuracy  : {acc:.6f}\n")
        f.write(f"Training Time (s)    : {train_duration:.2f}\n")
        f.write(f"Total Runtime (s)    : {total_runtime:.2f}\n")
        f.write("---------------------------------------------------------\n")
        f.write("Hyperparameters:\n")
        f.write(f"  Trees (N_ESTIMATORS): {N_ESTIMATORS}\n")
        f.write(f"  Max Depth          : {MAX_DEPTH}\n")
        f.write(f"  Learning Rate      : {LEARNING_RATE}\n")
        f.write(f"  Subsample          : {SUBSAMPLE}\n")
        f.write(f"  Colsample Bytree   : {COLSAMPLE_BYTREE}\n")
        f.write(f"  Random State       : {RANDOM_STATE}\n")
        f.write("=========================================================\n")

    print(f"Saved metrics to: {metrics_file}")
    print(f"Total Execution Time: {total_runtime:.2f} seconds")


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