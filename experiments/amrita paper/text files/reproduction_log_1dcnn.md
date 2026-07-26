# Reproduction Log – 1D CNN (Amrita University)

## Project
Machine Learning Based Differential Cryptanalysis of ASCON-320

**Objective**

Reproduce the 1D CNN implementation proposed in the Amrita University paper using a modern TensorFlow/Keras environment before conducting further experiments and architectural improvements.

---

# Environment

Operating System:
- Windows 11

Python:
- Python 3.11

TensorFlow:
- 2.21.0

Keras:
- Keras 3 (bundled with TensorFlow)

Virtual Environment:
- .venv

---

# Repository Structure

```
cnn reproduction/
│
├── datasets/
│   └── cc/
│       ├── CCdataset-new-4.csv
│       └── CClabel-new-4.csv
│
├── freshly_trained_nets/
│
├── models/
│
├── outputs/
│
├── cc-create.py
├── cnn1d.py
├── conv2d.py
├── eval-and-splitting.py
└── PC-create.py
```

---

# Dataset Used

Current debugging dataset:

- Samples: 1,000
- Feature Length: 640 bits
- Labels: Binary

This reduced dataset was used only to verify that the complete pipeline executes correctly.

The original paper uses **1,000,000 samples**, which will be used in the reproduction experiments.

---

# Compatibility Changes Required

The original implementation was written using an older TensorFlow/Keras version.

Several modifications were necessary for compatibility with TensorFlow 2.21 / Keras 3.

---

## 1. Model Loading

Original

```python
model = load_model(wdir + "BestModel.h5")
```

Updated

```python
model = load_model(wdir + "BestModel.h5", compile=False)
```

Reason

Keras 3 cannot deserialize the legacy training configuration (`keras.metrics.mse`) stored inside older HDF5 models.

The model only needs to be loaded for exporting weights and inference, therefore recompilation is unnecessary.

---

## 2. Weight Saving

Original

```python
model.save_weights("model_ascon_PC-3-1dcnn.h5")
```

Updated

```python
model.save_weights("model_ascon_PC-3-1dcnn.weights.h5")
```

Reason

Keras 3 requires all weight files to end with the suffix:

```
.weights.h5
```

---

## 3. Dataset Paths

Original implementation contained absolute Windows paths from the author's machine.

Example:

```python
C:\Users\...
```

These were replaced with project-relative paths.

Example

```python
datasets/cc/CCdataset-new-4.csv
datasets/cc/CClabel-new-4.csv
```

This makes the repository portable across systems.

---

## 4. Model Paths

Model loading paths were updated to use the local project directory.

Example

```python
models/model_ascon_PC-3-1dcnn.json
models/model_ascon_PC-3-1dcnn.weights.h5
```

---

## 5. Debugging History

During debugging the following issues were encountered:

- Dataset path not found
- Missing BestModel.h5
- Legacy Keras deserialization error
- Legacy weight filename convention
- Working-directory mismatch

All issues were resolved successfully.

---

# Pipeline Verification

The following stages execute successfully.

```
Dataset Generation
        ✓

↓

CNN Training
        ✓

↓

5-Fold Cross Validation
        ✓

↓

Checkpoint Saving
        ✓

↓

Best Model Selection
        ✓

↓

Model Export
        ✓

↓

Model Reload
        ✓

↓

Prediction
        ✓

↓

Confusion Matrix
        ✓

↓

Classification Report
        ✓
```

---

# Current Results

Debug Dataset

Samples:
- 1,000

Observed validation accuracy:

Approximately **55–57%**

These results are **not intended for comparison with the paper**, since the published work trains on **1,000,000 samples**.

The objective of this phase was pipeline verification.

---

# Next Steps

1. Generate the full 1,000,000-sample CC dataset.

2. Reproduce the published 1D CNN experiment.

3. Record:

- Training time
- Validation accuracy
- Confusion matrix
- Classification report

4. Compare reproduced results with the published paper.

5. Implement the 2D CNN architecture.

6. Implement an RNN-based distinguisher.

7. Compare all classifiers under identical experimental conditions:

- MLP
- Random Forest
- XGBoost
- 1D CNN
- 2D CNN
- RNN

---

# Notes

This repository now contains a fully functional implementation of the complete 1D CNN pipeline adapted for TensorFlow 2.21 / Keras 3 while preserving the original architecture proposed in the reference paper.

Future modifications will be performed only after establishing this implementation as the experimental baseline.