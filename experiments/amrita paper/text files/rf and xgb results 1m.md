Random Forest

We did run Random Forest on the full 1M dataset.

The results were:

Dataset: 1M
Training samples: 800,000
Testing samples: 200,000
Features: 640
Trees: 100
Results
Training Accuracy: 100.00%
Testing Accuracy: 50.1575%

Confusion Matrix:

[[54266 45773]
 [53912 46049]]

Classification Report:

Accuracy: 50.16%

Class 0
Precision: 0.50
Recall:    0.54
F1-score:  0.52

Class 1
Precision: 0.50
Recall:    0.46
F1-score:  0.48

The takeaway was that Random Forest completely memorized the training set but generalized no better than random guessing.



XGBoost

We also implemented XGBoost.

Initially it still printed "Training Random Forest..." because you'd copied rf.py to create xgboost.py and hadn't changed the print statements yet. You later fixed that.

The results you showed were:

Training Accuracy: 59.78%
Testing Accuracy: 49.92%

Confusion Matrix:

[[50496 49543]
 [50618 49343]]

So XGBoost actually performed worse than Random Forest on the test set.

Overall comparison
Model	Dataset	Train Acc	Validation/Test Acc
1D CNN (baseline)	1M	~80%	~50.19%
2D CNN	1M	~76–80%	~50.17%
Random Forest	1M	100%	50.16%
XGBoost	1M	59.8%	49.92%

The consistent pattern across all models is that validation/test accuracy stays around 50%, suggesting the challenge is not model capacity but finding a representation that captures a real distinguishing signal in the data.

So yes—we did complete the full 1M runs for both Random Forest and XGBoost. They were finished before we shifted our focus entirely to improving the 1D CNN architecture.