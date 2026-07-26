1D CNN Improvement Experiments
Objective

The objective of this work is to reproduce the baseline 1D CNN architecture proposed in the Amrita University study for CNN-based cryptanalysis of ASCON and investigate whether carefully controlled architectural or training modifications can improve its generalization performance.

To ensure fair comparison, each experiment modifies only one component of the baseline while keeping all remaining parameters unchanged.

The 100k dataset is used as a rapid screening benchmark, while the final selected architecture will be evaluated on the complete 1M dataset.

Baseline Architecture

The reproduced baseline consists of a residual 1D CNN trained for binary classification.

Baseline Configuration
Parameter	Value
Dataset	CC Dataset (100k Screening)
Model	Residual 1D CNN
Loss	Mean Squared Error (MSE)
Optimizer	Adam
Learning Rate	Cyclic (0.002 → 0.0001)
Batch Size	5000
Residual Depth	3
Filters	32
Kernel Size	3
Dense Layers	640 → 640 → 640
L2 Regularization	1e-5
Epochs	2
Hyperparameter Exploration

The first phase of experimentation focused on determining whether improvements could be achieved through conventional hyperparameter tuning.

Experiment 1 — Binary Cross Entropy Loss
Modification

Replaced Mean Squared Error (MSE) with Binary Cross Entropy (BCE).

Motivation

BCE is the standard loss function for binary classification and may improve optimization.

Results
Metric	Value
Best Training Accuracy	82.83%
Best Validation Accuracy	49.97%
Observation

Training accuracy increased slightly, but validation performance decreased.

Conclusion

BCE did not improve generalization.

Experiment 2 — Increased Filters
Modification

Conv1D filters:

32 → 64
Motivation

Increasing the number of feature maps may improve representational capacity.

Results
Metric	Value
Best Training Accuracy	81.01%
Best Validation Accuracy	50.06%
Conclusion

Higher capacity did not translate into improved validation accuracy.

Experiment 3 — Increased Residual Depth
Modification

Residual blocks:

3 → 4
Motivation

Evaluate whether a deeper feature extractor improves learning.

Results
Metric	Value
Best Training Accuracy	84.32%
Best Validation Accuracy	50.04%
Conclusion

The deeper network learned the training data better but failed to improve generalization.

Experiment 4 — Reduced Learning Rate
Modification

Learning rate:

0.002 → 0.001
Motivation

Slower optimization may reduce overfitting.

Results
Metric	Value
Best Training Accuracy	92.65%
Best Validation Accuracy	49.94%
Conclusion

Training improved substantially while validation remained unchanged.

Experiment 5 — Stronger L2 Regularization
Modification
1e-5 → 1e-4
Motivation

Increase regularization strength to reduce overfitting.

Results
Metric	Value
Best Training Accuracy	91.77%
Best Validation Accuracy	49.91%
Conclusion

Additional regularization reduced training performance without improving validation.

Experiment 6 — Longer Training
Modification

Training epochs:

2 → 5
Motivation

Determine whether the model was undertrained.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.05%
Observation

The network completely memorized the training set.

Conclusion

Optimization is not the limiting factor.

Experiment 7 — Dropout Regularization
Modification

Added Dropout (0.3) after Dense1 and Dense2.

Motivation

Reduce overfitting.

Results
Metric	Value
Best Training Accuracy	77.30%
Best Validation Accuracy	50.07%
Conclusion

Dropout reduced training accuracy while leaving validation unchanged.

Experiment 8 — Smaller Batch Size
Modification

Batch size:

5000 → 1024
Motivation

Smaller mini-batches often improve generalization.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.20%
Conclusion

This produced the strongest and most consistent improvement among all hyperparameter experiments.

Experiment 9 — Intermediate Batch Size
Modification

Batch size:

5000 → 2048
Motivation

Verify whether the improvement observed with batch size 1024 generalizes.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.10%
Conclusion

Performance declined relative to batch size 1024.

Experiment 10 — AdamW Optimizer
Modification

Replaced Adam with AdamW.

Motivation

Evaluate whether decoupled weight decay improves generalization.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.16%
Conclusion

AdamW provided no meaningful improvement over the standard Adam optimizer.

Architectural Exploration

After hyperparameter tuning failed to improve validation performance consistently, experimentation shifted toward architectural modifications.

Experiment 11 — Dense Head Redesign
Modification

Dense classifier changed from

640 → 640 → 640

to

640 → 320 → 160
Motivation

A gradual reduction in feature dimensionality may preserve learned representations more effectively.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.23%
Conclusion

The redesigned classifier memorized the training data but did not improve generalization. This suggests that the classifier head is unlikely to be the primary bottleneck.

Experiment 12 — Larger Convolution Kernel
Modification

Kernel size:

3 → 5
Motivation

A larger receptive field may capture wider local dependencies created by ASCON's diffusion layer.

Results
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.43% (single run)
Observation

Although one run produced the highest validation accuracy observed during screening, repeated runs failed to consistently reproduce the improvement.

Conclusion

The effect of increasing kernel size appears inconclusive and is likely within the variance of the training process.

Experiment 13
Change

Modified the residual block to follow the post-activation residual design.

Original residual block:

Conv
↓
BN
↓
ReLU
↓
Conv
↓
BN
↓
ReLU
↓
Add

Modified residual block:

Conv
↓
BN
↓
ReLU
↓
Conv
↓
BN
↓
Add
↓
ReLU
Motivation

Investigate whether applying the activation function after the residual addition improves gradient propagation and feature learning, following a more conventional ResNet residual formulation.

Result
Metric	Value
Best Training Accuracy	90.86%
Best Validation Accuracy	49.99%

Experiment 14 — Squeeze-and-Excitation Block
Change

Inserted an SE block after the second convolution in each residual block.

Motivation

Enable channel-wise attention by allowing the network to adaptively weight convolutional feature maps before the residual addition.

Result
Metric	Value
Best Training Accuracy	95.06%
Best Validation Accuracy	50.25%
Conclusion

The SE block altered the feature learning process and reduced training accuracy but did not produce a substantial improvement in validation accuracy. The observed performance was comparable to the strongest baseline configurations.


Experiment 15
Change

Increased the number of training epochs from 5 → 10 while keeping the original Amrita baseline architecture unchanged.

Motivation

The 1M experiments indicated that the model no longer achieved high training accuracy after five epochs, suggesting that the network might be undertrained on larger datasets. This experiment evaluated whether longer training improves the baseline model on the 100k dataset.

Configuration
Parameter	Value
Dataset	CC (100k)
Architecture	Original Amrita 1D CNN
Batch Size	5000
Learning Rate	Cyclic (0.002 → 0.0001)
Epochs	10
Folds	3
Result
Metric	Value
Best Training Accuracy	100.00%
Best Validation Accuracy	50.26%
Conclusion

Increasing the number of training epochs enabled the network to fully memorize the training data but did not produce a meaningful improvement in validation accuracy. The results suggest that, on the 100k dataset, additional optimization beyond five epochs primarily increases memorization rather than improving generalization.


Summary of Findings

Across twelve controlled experiments, the following observations emerged:

The reproduced baseline architecture was successfully validated.
The network consistently achieved nearly perfect training accuracy, demonstrating that model capacity is sufficient.
Conventional hyperparameter tuning (loss function, optimizer, learning rate, regularization, depth, filters, and training duration) did not produce meaningful improvements in validation accuracy.
Batch size had the greatest influence on validation performance, with 1024 producing the strongest and most consistent results.
Architectural modifications to the dense classifier and convolution kernel produced only marginal or inconsistent improvements.
The primary limitation appears to be generalization rather than optimization or model capacity.
Current Best Configuration
Parameter	Value
Optimizer	Adam
Loss	MSE
Learning Rate	0.001
Batch Size	1024
Filters	32
Residual Depth	3
Kernel Size	3
L2 Regularization	1e-5
Epochs	5
Planned Experiments

The remaining experiments will focus exclusively on architectural improvements.

 Residual block redesign
 Attention-enhanced CNN (SE/Channel Attention)
 Select the most promising architecture
 Evaluate the final architecture on the 1M dataset






 # Current Best Configuration (100k Screening)

| Parameter | Value |
|-----------|-------|
| Architecture | Original Residual CNN |
| Loss | MSE |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 1024 |
| Filters | 32 |
| Depth | 3 |
| L2 | 1e-5 |
| Epochs | 5 |


## Research Notes

- Successfully reproduced the Amrita University 1D CNN baseline.
- Multiple architectural modifications, including increased filters, deeper networks, dense head redesign, modified residual blocks, larger kernels, and SE attention, did not produce consistent improvements in validation accuracy.
- Conventional optimization changes (learning rate, optimizer, regularization, dropout, and longer training) similarly failed to produce reproducible validation gains.
- Batch size had the greatest influence among all evaluated hyperparameters, with batch size 1024 producing the strongest screening performance.
- On the 100k dataset, the network rapidly memorized the training data, while validation accuracy remained close to random guessing, indicating limited generalization.
- On the 1M dataset, the model no longer achieved high training accuracy after five epochs, suggesting that the larger dataset may require a different training schedule. This observation motivated a controlled epoch study on the baseline architecture.