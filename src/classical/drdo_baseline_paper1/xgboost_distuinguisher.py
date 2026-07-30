# =========================================================
# Imports
# =========================================================
from datetime import datetime
import math
from pathlib import Path
import statistics
from typing import Dict, List, Tuple, Union

import ascon
import gift
import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from tqdm import trange

# =========================================================
# Configuration
# =========================================================
CIPHER_NAME = "ASCON320"

LOOPS = 50
VALIDATE = False
NUM_ACCURACY_RUNS = 10

# Cipher-specific parameters
if CIPHER_NAME == "ASCON320":
    BLOCK_SIZE = 320
    NUM_ROUNDS = 4
    ML_ROUNDS = 4
    BIT_SIZE = 40
    CLASSICAL_DATA = 2**0
    TEST_DATA = 2**19
    BETA = 2**18
    CUT_OFF = 125161
    ACC_ARR = [0, 0, 0, 0, 0.5022529959678650]
    INPUT_DIFF = [
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000001,
    ]
    INPUT_DIFF_ML = [
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000000,
        0x0000000000000001,
    ]
elif CIPHER_NAME == "GIFT128":
    BLOCK_SIZE = 128
    NUM_ROUNDS = 8
    ML_ROUNDS = 6
    BIT_SIZE = 128
    CLASSICAL_DATA = 2**10
    TEST_DATA = 2**16
    BETA = 2**18
    CUT_OFF = 112189
    ACC_ARR = (
        [0, 0, 0, 0, 0, 0.83, 0.58]
        if BIT_SIZE == BLOCK_SIZE
        else [0, 0, 0, 0, 0, 0.72, 0.56, 0.51]
    )
    INPUT_DIFF = [
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x11,
        0x00,
        0x00,
        0x00,
        0x00,
    ]
    INPUT_DIFF_ML = [
        0x00,
        0x02,
        0x02,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
        0x00,
    ]
else:
    raise ValueError(f"Unsupported cipher: {CIPHER_NAME}")

ACC = ACC_ARR[ML_ROUNDS]

# =========================================================
# Paths & Model Initialization
# =========================================================
BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "saved_models_xgb"
MODEL_PATH = MODEL_DIR / f"xgb_{CIPHER_NAME.lower()[:5]}.pkl"

RESULT_DIR = BASE_DIR / "xgb_results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_DIR = RESULT_DIR / "graphs"
GRAPH_DIR.mkdir(parents=True, exist_ok=True)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"XGBoost model not found at: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)
model.n_jobs = -1


# =========================================================
# Helper Functions
# =========================================================
def get_cipher():
    """Return the corresponding module for the active CIPHER_NAME."""
    if CIPHER_NAME == "GIFT128":
        return gift
    elif CIPHER_NAME == "ASCON320":
        return ascon
    raise ValueError(f"Unsupported cipher: {CIPHER_NAME}")


def get_bit_range() -> List[int]:
    """Compute the targeted bit range for model sliced inputs."""
    if BIT_SIZE < BLOCK_SIZE:
        if CIPHER_NAME == "GIFT128":
            return list(range(0, BLOCK_SIZE, 8))
        elif CIPHER_NAME == "ASCON320":
            return list(range(7 * BLOCK_SIZE // 8, BLOCK_SIZE))
    return list(range(BLOCK_SIZE))


def predict_probabilities(
    n: int, rounds: int, data_type: int, bit_range: List[int]
) -> np.ndarray:
    """Generate test data difference features and predict class 1 probabilities safely with float32 casting."""
    cipher = get_cipher()
    X, _ = cipher.make_td_diff(n, 1, rounds, data=data_type)
    X_test = X[:, bit_range] if BIT_SIZE < BLOCK_SIZE else X
    X_test = X_test.astype(np.float32, copy=False)
    return model.predict_proba(X_test)[:, 1]


def cal_accuracy(
    tp_arr: Union[List[int], np.ndarray], cutoff: float, loop: int
) -> float:
    """Calculate accuracy based on true positive counts against a threshold cutoff."""
    tp_arr = np.array(tp_arr)
    real_correct = np.sum(tp_arr[:loop] > cutoff)
    random_correct = np.sum(tp_arr[loop:] <= cutoff)

    accuracy = (real_correct + random_correct) * 100 / (2 * loop)
    print(
        f"TP_Real Count: {real_correct} | TP_Random Count: {random_correct} | Accuracy: {accuracy:.2f}%"
    )
    return accuracy


# =========================================================
# Core Prediction & Distinguisher Logic
# =========================================================
def prediction(
    n: int,
    input_diff: List[int],
    input_diff_ml: List[int],
    num_rounds: int,
    class_data: int,
    ml_rounds: int,
    acc: float,
    bit_size: int,
    loop: int,
) -> float:
    """Run distinguishing experiments and log/save statistical results."""
    cipher = get_cipher()
    bit_range = get_bit_range()

    formatted_diff = "".join(
        [hex(i)[2:].zfill(2) for i in input_diff]
    ).upper()
    formatted_diff_ml = "".join(
        [hex(i)[2:].zfill(2) for i in input_diff_ml]
    ).upper()

    print("=" * 60)
    print("Distinguisher Prediction Phase")
    print("=" * 60)
    print(f"Cipher Name            : {CIPHER_NAME}")
    print(f"Target Bit Size        : {bit_size}")
    print(f"Input Diff (Data)      : {formatted_diff}")
    print(f"Input Diff (ML Model)  : {formatted_diff_ml}")
    print(f"Prediction Data Size   : 2^{int(math.log(n, 2))}")
    print(f"Classical Data Size    : 2^{int(math.log(class_data, 2))}")
    print(f"Total Rounds           : {num_rounds}")
    print(f"ML Rounds              : {ml_rounds}")
    print(f"Model Baseline Accuracy: {acc}")
    print(f"Total Experiments      : {2 * loop}")
    print("=" * 60)

    print("\nCalculating Accuracies for Real and Random Baseline Cases...")
    cipher.diff_arr = input_diff_ml
    X, Y = cipher.make_td_diff(n, 1, ml_rounds, data=2)
    X_test = X[:, bit_range] if bit_size < BLOCK_SIZE else X
    X_test = X_test.astype(np.float32, copy=False)
    pred = model.predict(X_test)
    accuracy2 = accuracy_score(Y, pred)
    print(f"Model Test Accuracy = {accuracy2:.6f}")

    print("\nEvaluating All Real Case...")
    tp_real_counts = []
    for _ in range(NUM_ACCURACY_RUNS):
        P = predict_probabilities(n, ml_rounds, 1, bit_range)
        tp_real_counts.append(np.sum(P > 0.5) / n)

    accuracy1 = min(tp_real_counts)
    print(f"TP Accuracy (Real Min): {accuracy1:.6f}")

    print("\nEvaluating All Random Case...")
    tp_random_counts = []
    for _ in range(NUM_ACCURACY_RUNS):
        P = predict_probabilities(n, ml_rounds, 0, bit_range)
        tp_random_counts.append(np.sum(P > 0.5) / n)

    accuracy0 = max(tp_random_counts)
    print(f"TP Accuracy (Random Max): {accuracy0:.6f}")

    if accuracy1 == 0 and accuracy0 == 0:
        return 0.0

    # ---------------------------------------------------------
    # Distinguisher Evaluation Phase
    # ---------------------------------------------------------
    cipher.diff_arr = input_diff
    tp_arr = []

    print("\nMaking Predictions for All Real Data...")
    for _ in trange(loop):
        P = predict_probabilities(n, num_rounds, 1, bit_range)
        tp_arr.append(np.sum(P > 0.5))

    print("\nMaking Predictions for All Random Data...")
    for _ in trange(loop):
        P = predict_probabilities(n, num_rounds, 0, bit_range)
        tp_arr.append(np.sum(P > 0.5))

    avg_real = statistics.mean(tp_arr[:loop])
    avg_random = statistics.mean(tp_arr[loop:])
    diff = avg_real - avg_random

    min_real = min(tp_arr[:loop])
    max_random = max(tp_arr[loop:])

    cutoff_graph = (min_real + max_random) // 2
    cutoff_cal = math.ceil(
        max(
            2,
            n * accuracy0
            + (n // class_data) * (accuracy1 - accuracy0) * 0.5,
        )
    )

    print("\n" + "=" * 60)
    print("Prediction Summary")
    print("=" * 60)
    print(f"Average TP (Real)                : {avg_real}")
    print(f"Average TP (Random)              : {avg_random}")
    print(f"Difference in Average TP         : {diff}")
    print(f"Min TP (Real)                    : {min_real}")
    print(f"Max TP (Random)                  : {max_random}")
    print(f"Difference (Min Real - Max Rand) : {min_real - max_random}")
    print(f"Graph Cutoff                     : {cutoff_graph}")
    print(f"Calculated Cutoff                : {cutoff_cal}")
    print("=" * 60)

    print(f"\nResults for Graph Cutoff (Algo 3): {cutoff_graph}")
    graph_accuracy = cal_accuracy(tp_arr, cutoff_graph, loop)

    print(f"\nResults for Calculated Cutoff (Algo 4): {cutoff_cal}")
    calc_accuracy = cal_accuracy(tp_arr, cutoff_cal, loop)

    # Plot results
    xdata = list(range(1, loop + 1))
    ydata_1 = tp_arr[:loop]
    ydata_0 = tp_arr[loop : 2 * loop]

    plt.figure()
    plt.title(
        f"Rounds: {num_rounds} | Data Required: 2^{int(math.log(n, 2))}"
    )
    plt.xlabel("Experiment No.")
    plt.ylabel("No. of Predictions > 0.5")
    plt.plot(xdata, ydata_1, "o", label="TP", linestyle=":", color="green")
    plt.plot(xdata, ydata_0, "d", label="TN", linestyle=":", color="red")
    plt.legend()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = GRAPH_DIR / (
        f"{CIPHER_NAME}_{bit_size}bits_"
        f"{num_rounds}rounds_"
        f"2^{int(math.log(n, 2))}_{timestamp}.png"
    )
    plt.savefig(filename)
    print(f"\nGraph saved to: {filename}")
    plt.close()

    # Log metrics to file
    metrics_file = RESULT_DIR / "results.txt"
    with open(metrics_file, "a") as f:
        f.write("=" * 60 + "\n")
        f.write(f"Timestamp           : {timestamp}\n")
        f.write(f"Cipher              : {CIPHER_NAME}\n")
        f.write(f"Rounds              : {num_rounds}\n")
        f.write(f"ML Rounds           : {ml_rounds}\n")
        f.write(f"Bit Size            : {bit_size}\n")
        f.write(f"Classical Data      : 2^{int(math.log(class_data, 2))}\n")
        f.write(f"Data Complexity     : 2^{int(math.log(n, 2))}\n")
        f.write(f"Loop Count          : {loop}\n")
        f.write(f"Validation Mode     : {VALIDATE}\n\n")
        f.write(f"Model Test Accuracy : {accuracy2:.6f}\n")
        f.write(f"TP Accuracy (Real)  : {accuracy1:.6f}\n")
        f.write(f"TP Accuracy (Random): {accuracy0:.6f}\n\n")
        f.write(f"Graph Accuracy      : {graph_accuracy:.2f}%\n")
        f.write(f"Calculated Accuracy : {calc_accuracy:.2f}%\n")
        f.write(f"Average TP (Real)   : {avg_real}\n")
        f.write(f"Average TP (Random) : {avg_random}\n")
        f.write(f"Difference          : {diff}\n")
        f.write(f"Min TP (Real)       : {min_real}\n")
        f.write(f"Max TP (Random)     : {max_random}\n\n")
        f.write(f"Graph Cutoff        : {cutoff_graph}\n")
        f.write(f"Calculated Cutoff   : {cutoff_cal}\n")
        f.write("=" * 60 + "\n\n")

    return calc_accuracy


def validation(
    n: int,
    input_diff: List[int],
    input_diff_ml: List[int],
    num_rounds: int,
    class_data: int,
    ml_rounds: int,
    acc: float,
    bit_size: int,
    c_t: int,
    loop: int,
) -> float:
    """Run validation check using a pre-defined manual threshold cutoff."""
    cipher = get_cipher()
    bit_range = get_bit_range()

    formatted_diff = "".join(
        [hex(i)[2:].zfill(2) for i in input_diff]
    ).upper()
    formatted_diff_ml = "".join(
        [hex(i)[2:].zfill(2) for i in input_diff_ml]
    ).upper()

    print("=" * 60)
    print("Distinguisher Validation Phase")
    print("=" * 60)
    print(f"Cipher Name            : {CIPHER_NAME}")
    print(f"Target Bit Size        : {bit_size}")
    print(f"Input Diff (Data)      : {formatted_diff}")
    print(f"Input Diff (ML Model)  : {formatted_diff_ml}")
    print(f"Data Required (Beta)   : 2^{int(math.log(n, 2))}")
    print(f"Classical Data Size    : 2^{int(math.log(class_data, 2))}")
    print(f"Total Rounds           : {num_rounds}")
    print(f"ML Rounds              : {ml_rounds}")
    print(f"Model Baseline Accuracy: {acc}")
    print(f"Cutoff Threshold (C_T) : {c_t}")
    print(f"Total Experiments      : {2 * loop}")
    print("=" * 60 + "\n")

    cipher.diff_arr = input_diff
    tp_arr = []

    print("Making Predictions for All Real Data:")
    for l in range(loop):
        P = predict_probabilities(n, num_rounds, 1, bit_range)
        tp_predictions_count = int(np.sum(P > 0.5))
        if l == 0:
            print(
                f"\nREAL DATA\nMin prob: {np.min(P):.4f} | Max prob: {np.max(P):.4f} | Mean prob: {np.mean(P):.4f} | TP count: {tp_predictions_count}"
            )
        tp_arr.append(tp_predictions_count)

    print("\nMaking Predictions for All Random Data:")
    for l in range(loop):
        P = predict_probabilities(n, num_rounds, 0, bit_range)
        tp_predictions_count = int(np.sum(P > 0.5))
        if l == 0:
            print(
                f"\nRANDOM DATA\nMin prob: {np.min(P):.4f} | Max prob: {np.max(P):.4f} | Mean prob: {np.mean(P):.4f} | TP count: {tp_predictions_count}"
            )
        tp_arr.append(tp_predictions_count)

    print(f"\nResults for Manual Cutoff (Validation Threshold C_T: {c_t}):")
    return cal_accuracy(tp_arr, c_t, loop)


def distinguisher(
    n: int,
    num_rounds: int,
    ml_rounds: int,
    class_data: int,
    acc: float,
    input_diff: List[int],
    input_diff_ml: List[int],
    bit_size: int,
    loop: int,
    validate: bool,
    beta: int,
    c_t: int,
) -> float:
    """Wrapper function to execute either validation or prediction phase."""
    if validate:
        return validation(
            n,
            input_diff,
            input_diff_ml,
            num_rounds,
            class_data,
            ml_rounds,
            acc,
            bit_size,
            c_t,
            loop,
        )
    return prediction(
        n,
        input_diff,
        input_diff_ml,
        num_rounds,
        class_data,
        ml_rounds,
        acc,
        bit_size,
        loop,
    )


# =========================================================
# Main Execution
# =========================================================
if __name__ == "__main__":
    distinguisher(
        n=TEST_DATA,
        num_rounds=NUM_ROUNDS,
        ml_rounds=ML_ROUNDS,
        class_data=CLASSICAL_DATA,
        acc=ACC,
        input_diff=INPUT_DIFF,
        input_diff_ml=INPUT_DIFF_ML,
        bit_size=BIT_SIZE,
        loop=LOOPS,
        validate=VALIDATE,
        beta=BETA,
        c_t=CUT_OFF,
    )