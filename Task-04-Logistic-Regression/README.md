# Task 4: Binary Classification with Logistic Regression (Breast Cancer Wisconsin)

Binary classifier built with **Scikit-learn**, **Pandas**, **Matplotlib**, and **Seaborn** on the Breast Cancer Wisconsin (Diagnostic) dataset for the Elevate Labs AI & ML Internship (Task 4).

## What This Project Covers

- **Data audit & target encoding:** Checked 569 tumor samples across 30 numeric cell-nuclei measurements (`0` missing values, `0` duplicates). Mapped `Malignant` to `1` (positive class, `212` samples / `37.3%`) and `Benign` to `0` (`357` samples / `62.7%`) so precision and recall directly measure cancer detection performance.
- **Leakage-free preprocessing:** Used a stratified 80/20 split (`455` train / `114` test, `random_state=42`) to preserve class balance, and fit `StandardScaler` on `X_train` only before transforming `X_test`.
- **Model fitting & cross-validation:** Trained `LogisticRegression(max_iter=1000)` and verified generalization with 5-fold stratified CV using a `Pipeline` (`ROC-AUC = 0.9953 ± 0.0053`, `Accuracy = 0.9737 ± 0.0166`).
- **Evaluation & sigmoid interpretation:** Evaluated confusion matrices, precision, recall, F1, ROC-AUC (`0.9960`), and PR-AUC (`0.9943`), and plotted how the sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$ maps linear logit scores $z = w^T x + b$ into probabilities.
- **Threshold tuning:** Swept decision cutoffs from `0.20` to `0.80` and compared the default `0.50` threshold against a screening-oriented `0.30` threshold.

## Model Results (Test Set, n = 114)

| Threshold | Accuracy | Precision | Recall | Specificity | F1-Score | Confusion Matrix (TN / FP / FN / TP) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50 (Default)** | 0.9649 | 0.9750 | 0.9286 | 0.9861 | 0.9512 | `71 / 1 / 3 / 39` |
| **0.30 (Tuned)** | **0.9825** | **0.9762** | **0.9762** | **0.9861** | **0.9762** | **`71 / 1 / 1 / 41`** |

- **Test ROC-AUC:** `0.9960`
- **Test PR-AUC (Average Precision):** `0.9943`
- **5-Fold Stratified CV:** Accuracy `0.9737 ± 0.0166`, Precision `0.9863 ± 0.0182`, Recall `0.9436 ± 0.0525`, ROC-AUC `0.9953 ± 0.0053`

## Key Takeaways

1. **Why `0.30` beats `0.50` here:** In cancer screening, a False Negative (missing a malignant tumor) carries a much higher cost than a False Positive. On the sigmoid plot, two malignant test samples sit just below `p = 0.50` (slightly negative logit `z`). Lowering the cutoff from `0.50` to `0.30` catches both of them — reducing False Negatives from `3` to `1` and lifting Malignant Recall from `92.9%` to `97.6%` — without adding a single False Positive (`FP` stays at `1`).
2. **Sigmoid check:** Computing $1 / (1 + e^{-z})$ manually from `decision_function(X_test_scaled)` matches `predict_proba(X_test_scaled)[:, 1]` down to machine precision (`max |diff| = 0.00e+00`).
3. **Top predictors of malignancy:** After standardizing all 30 features, the strongest positive log-odds weights belong to `worst texture` (`+1.434`), `radius error` (`+1.233`), `worst symmetry` (`+1.061`), `mean concave points` (`+0.953`), and `worst concavity` (`+0.911`), while `compactness error` (`-0.907`) shifts predictions toward benign.

## Visual Highlights

### Sigmoid Mapping & Linear Logits

![Sigmoid Curve and Logits](plots/03_sigmoid_curve_and_logits.png)

### ROC & Precision-Recall Curves

![ROC and PR Curves](plots/02_roc_and_pr_curves.png)

### Threshold Tuning & Confusion Matrices (`0.50` vs `0.30`)

![Threshold Tuning and Confusion Matrices](plots/04_threshold_tuning_and_cm.png)

### Top Standardized Feature Coefficients

![Top Standardized Coefficients](plots/05_feature_coefficients.png)

## Repository Structure

```text
Task-04-Logistic-Regression/
├── data/
│   └── breast_cancer.csv
├── notebooks/
│   └── breast_cancer_logistic_regression.ipynb   # Executed walkthrough notebook
├── plots/
│   ├── 01_class_distribution_and_features.png
│   ├── 02_roc_and_pr_curves.png
│   ├── 03_sigmoid_curve_and_logits.png
│   ├── 04_threshold_tuning_and_cm.png
│   └── 05_feature_coefficients.png
├── classification.py                              # Reproducible training, CV & plot script
├── interview_questions.md                         # Answers to Task 4 interview questions
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python classification.py
```

To step through the analysis interactively, open `notebooks/breast_cancer_logistic_regression.ipynb` in Jupyter or VS Code.
