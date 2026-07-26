# Machine Learning-Based Differential Cryptanalysis of ASCON-320

Implementation and comparative evaluation of classical machine learning and deep learning models for differential cryptanalysis of the **4-round ASCON-320 authenticated encryption algorithm**.

This repository contains the work completed during my research internship at the **Scientific Analysis Group (SAG), Defence Research and Development Organisation (DRDO), India**.

---

# Project Overview

The objective of this project was to reproduce existing machine learning-based differential distinguishers for ASCON-320 and investigate whether alternative learning algorithms could improve distinguishing performance on the 4-round permutation.

The project was divided into two research phases.

---

# Phase I – DRDO Baseline Reproduction

Based on the paper:

> **ML based Improved Differential Distinguisher with High Accuracy: Application to GIFT-128 and ASCON**  
> *Tarun Yadav, Manoj Kumar*

### Objectives

- Reproduce the published MLP-based distinguisher
- Understand the complete preprocessing and training pipeline
- Implement Random Forest distinguisher
- Implement XGBoost distinguisher
- Compare the performance of classical machine learning models

### Models Implemented

- Multi-Layer Perceptron (Baseline)
- Random Forest
- XGBoost

Source Code

```
src/classical/drdo_baseline_paper1
src/preprocessing/drdo_baseline_paper1
experiments/drdo_baseline_paper1
```

---

# Phase II – Amrita University Reproduction & Comparative Study

Based on the CNN-based distinguisher proposed by Amrita University.

### Objectives

- Reproduce the published 1D CNN architecture
- Reproduce the published 2D CNN architecture
- Perform systematic hyperparameter optimization
- Evaluate Random Forest and XGBoost on the complete 1M dataset
- Design and evaluate a GRU-based recurrent neural network
- Compare multiple machine learning paradigms under a unified experimental framework

### Models Implemented

- 1D CNN
- 2D CNN
- Random Forest
- XGBoost
- GRU
- LSTM (proposed)

Source Code

```
src/cnn
src/rnn
src/classical/amrita paper
src/preprocessing/amrita paper
src/evaluation
experiments/amrita paper
```

---

# Repository Structure

```
├── experiments/
│   ├── amrita paper
│   └── drdo_baseline_paper1
│
├── graphs/
│
├── reports/
│   ├── Progress Report I
│   ├── Progress Report II
│   ├── Combined Progress Report (I & II)
│   └── Progress Report III
│
└── src/
    ├── classical/
    ├── cnn/
    ├── preprocessing/
    ├── evaluation/
    └── rnn/
```

---

# Experimental Highlights

### Classical Machine Learning

- Random Forest implementation
- XGBoost implementation
- Hyperparameter tuning
- Comparative evaluation

### Convolutional Neural Networks

- Reproduced published 1D CNN
- Reproduced published 2D CNN
- Batch size optimization
- Kernel size experiments
- Optimizer comparison
- Residual block evaluation
- Squeeze-and-Excitation (SE) block evaluation

### Recurrent Neural Networks

- Designed and implemented GRU architecture
- Investigated LSTM architecture
- Comparative evaluation with CNN models

---

# Key Findings

- Successfully reproduced the published 1D CNN and 2D CNN distinguishers.
- Reproduced the 2D CNN with a training accuracy of **76.42%**, improving upon the **66.74%** reported in the reference implementation while maintaining comparable validation performance.
- Implemented Random Forest and XGBoost distinguishers and evaluated them using the complete 1M dataset.
- Designed and evaluated a GRU-based recurrent neural network for sequential cryptanalysis.
- Conducted extensive hyperparameter experiments including optimizer selection, batch size, kernel size, residual connections, and attention mechanisms.
- Established a comparative benchmark across classical machine learning, convolutional neural networks, and recurrent neural networks for differential cryptanalysis of ASCON-320.

---

# Technologies

- Python
- TensorFlow / Keras
- Scikit-learn
- XGBoost
- NumPy
- Pandas
- Matplotlib

---

# Datasets

The datasets used during experimentation (10k, 100k, and 1M ciphertext pairs) are **not included** in this repository due to their size.

Dataset generation and preprocessing scripts are available under:

```
src/preprocessing/
```

---

# Reports

The repository includes the internship reports documenting the progression of the research project.

- Progress Report I
- Progress Report II
- Combined Progress Report (I & II)
- Progress Report III

---

# Future Work

Potential directions for future research include:

- Transformer-based distinguishers
- Hybrid CNN-RNN architectures
- Advanced feature extraction techniques
- Evaluation on higher-round ASCON permutations

---

# Acknowledgements

This work was completed as part of a research internship at the **Scientific Analysis Group (SAG), Defence Research and Development Organisation (DRDO), India**.

The repository builds upon the published research of **Tarun Yadav et al.** and the CNN-based differential cryptanalysis work from **Amrita University**, while extending these studies through additional implementations, comparative evaluations, and experimental analysis.