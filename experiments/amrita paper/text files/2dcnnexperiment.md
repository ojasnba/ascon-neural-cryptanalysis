Experiment 1

Change

Batch size: 5000 → 1024

Motivation

Smaller mini-batches may improve generalization by introducing noisier gradient updates.

Result

Metric	Value
Best Training Accuracy	98.81%
Best Validation Accuracy	50.33%

Conclusion

The smaller batch size successfully trained the model to high training accuracy. Validation performance should be compared against the reproduced baseline to determine whether the change provides a meaningful improvement.


Experiment 2

Change

Increase convolution kernel size from 3 × 3 to 5 × 5.

Results

Run	Best Train	Best Validation
1	99.98%	51.095%
2	99.99%	50.918%
Average	99.99%	51.01%

Conclusion

Increasing the convolution kernel size consistently improved validation accuracy across two independent runs while maintaining near-perfect training accuracy. The larger receptive field appears to better capture the diffusion characteristics of ASCON, making this modification a strong candidate for the final 1M evaluation.

Experiment 3

Change

Replace the Adam optimizer with AdamW (weight_decay = 1e-5).

Motivation

AdamW decouples weight decay from gradient updates and has been shown to improve generalization in many deep learning applications.

Result

Metric	Value
Best Training Accuracy	99.98%
Best Validation Accuracy	50.37%

Conclusion

AdamW successfully optimized the network to near-perfect training accuracy but did not improve validation accuracy compared to the reproduced baseline or the kernel size = 5 experiment. The optimizer change was therefore not adopted.


Experiment 4

Change

Added a Squeeze-and-Excitation (SE) attention block after the second convolution in each residual block while keeping the kernel size fixed at 5.

Motivation

SE blocks adaptively recalibrate feature channels and have been shown to improve feature extraction in many convolutional architectures. The hypothesis was that emphasizing informative channels would improve the neural distinguisher.

Result

Metric	Value
Best Training Accuracy	99.98%
Best Validation Accuracy	50.16%

Conclusion

Adding SE attention reduced validation accuracy compared with the kernel size = 5 architecture. The experiment suggests that channel-wise attention is not beneficial for this cryptanalysis task, and the modification was not adopted.

