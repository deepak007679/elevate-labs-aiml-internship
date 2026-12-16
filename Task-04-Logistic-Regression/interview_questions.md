# Task 4 Interview Questions & Notes

Concise, practical answers to the Task 4 logistic regression interview questions, tied directly to the Breast Cancer Wisconsin classification run.

### 1. How does logistic regression differ from linear regression?
- **Task & output:** Linear regression predicts an unbounded continuous value ($y = w^T x + b$), whereas logistic regression solves classification by passing that linear score through a sigmoid function to output a probability in $(0, 1)$.
- **Loss function:** Linear regression minimizes Mean Squared Error (OLS), while logistic regression minimizes Binary Cross-Entropy (log-loss) via maximum likelihood estimation.
- **Robustness:** Fitting linear regression to `0`/`1` labels allows predictions below `0` or above `1` and makes the boundary sensitive to extreme points far from the split; logistic regression keeps outputs bounded and probability-calibrated.

### 2. What is the sigmoid function?
The sigmoid (logistic) function maps any real number $z \in (-\infty, +\infty)$ into the open interval $(0, 1)$:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

In logistic regression, $z = w^T x + b$ is the log-odds (logit) score. At $z = 0$, $\sigma(0) = 0.5$; large positive $z$ approaches $1$, and large negative $z$ approaches $0$. Its smooth S-shape gives clean gradients during optimization and lets us interpret the output directly as $P(y = 1 \mid x)$.

### 3. What is precision vs recall?
- **Precision** answers: *"Of all samples the model flagged as Malignant, how many actually were Malignant?"*
  `Precision = TP / (TP + FP)` — high precision minimizes false alarms.
- **Recall (Sensitivity)** answers: *"Of all truly Malignant tumors, how many did the model catch?"*
  `Recall = TP / (TP + FN)` — high recall minimizes missed positives.

In medical screening, missing a malignant case (`FN`) is far riskier than flagging a benign case for follow-up (`FP`), which is why tuning the threshold from `0.50` to `0.30` to raise recall from `0.9286` to `0.9762` (`FN`: `3 -> 1`) is worthwhile.

### 4. What is the ROC-AUC curve?
- The **ROC (Receiver Operating Characteristic) curve** plots True Positive Rate (`Recall`) against False Positive Rate (`1 - Specificity`) across every possible classification threshold from `1` down to `0`.
- **AUC (Area Under the Curve)** summarizes how well the model ranks positives above negatives regardless of cutoff: `0.50` equals random guessing, and `1.00` means perfect separation. Our model achieves `ROC-AUC = 0.9960` on the test set (`0.9953 ± 0.0053` across 5-fold CV).

### 5. What is the confusion matrix?
A 2×2 table comparing predicted labels against actual ground-truth labels:
- **TN (True Negative):** Benign predicted as Benign (`71` at `t=0.30`)
- **FP (False Positive):** Benign predicted as Malignant (`1` at `t=0.30`)
- **FN (False Negative):** Malignant predicted as Benign (`1` at `t=0.30`, down from `3` at `t=0.50`)
- **TP (True Positive):** Malignant predicted as Malignant (`41` at `t=0.30`)

Every core metric—accuracy, precision, recall, specificity, and F1—is computed directly from these four counts.

### 6. What happens if classes are imbalanced?
- **Misleading accuracy:** If 98% of rows are class `0`, predicting `0` for everything gives 98% accuracy while having `0%` recall on the minority class.
- **Biased boundary & threshold:** Standard log-loss weights each sample equally, so the intercept $b$ shifts toward the majority class and `0.50` becomes too conservative for catching the minority class.
- **How to handle it:** Use stratified splits, track **PR-AUC**, F1, and recall instead of raw accuracy, tune the decision threshold, or pass `class_weight="balanced"` (or use resampling like SMOTE on the training fold only).

### 7. How do you choose the threshold?
Never treat `0.50` as sacred—pick the cutoff on validation/CV probabilities based on **domain error costs** and **Precision-Recall / ROC curves**:
1. Plot Precision, Recall, and F1 across candidate thresholds (`0.05`–`0.95`).
2. If false negatives and false positives cost roughly the same, maximize F1 or Youden's J (`TPR - FPR`).
3. If one error is much costlier (like missed malignancies in screening), set a minimum acceptable recall (or specificity) target and pick the threshold that satisfies it with the highest precision. Here, `0.30` cut `FN` from `3` to `1` while keeping `FP = 1`.

### 8. Can logistic regression be used for multi-class problems?
Yes, via two standard extensions:
- **One-vs-Rest (OvR):** Fits $K$ separate binary logistic classifiers (class $k$ vs. all other classes) and picks the class with the highest predicted score.
- **Multinomial (Softmax Regression):** Fits a single joint model using the softmax function $\text{softmax}(z_k) = \frac{e^{z_k}}{\sum_j e^{z_j}}$ and cross-entropy loss so class probabilities naturally sum to `1` across all $K$ classes (the modern default in scikit-learn).
