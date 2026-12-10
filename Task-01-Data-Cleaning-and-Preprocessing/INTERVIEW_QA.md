# Elevate Labs AI & ML Internship — Task 1 Interview Questions & Answers

Detailed, practical answers grounded in the Titanic dataset preprocessing pipeline implemented in this repository.

---

### 1. What are the different types of missing data?

Missing data falls into three statistical mechanisms (Rubin's taxonomy):

1. **MCAR (Missing Completely at Random)**
   - Missingness is independent of both observed and unobserved values.
   - *Example:* A few lab samples dropped accidentally, or `Embarked` missing for 2 passengers (`0.22%`) with no systematic link to class or survival.
   - *Handling:* Simple deletion (if tiny) or mode/mean/median imputation introduces minimal bias.

2. **MAR (Missing at Random)**
   - Missingness depends on **other observed variables**, not on the missing value itself.
   - *Example in Titanic:* `Age` (`19.87%` missing) correlates with `Pclass` and passenger demographics (e.g., 3rd-class passengers had incomplete age records more often than 1st-class passengers).
   - *Handling:* Conditional/group-wise imputation — e.g., imputing `Age` by `(Pclass, Sex)` group median, or using `KNNImputer` / `IterativeImputer`.

3. **MNAR (Missing Not at Random)**
   - Missingness depends on the **unobserved value itself** or an unmeasured process.
   - *Example in Titanic:* `Cabin` (`77.10%` missing) — 3rd-class passengers generally were not assigned private cabins, so missing `Cabin` strongly signals lower ticket tier and lower survival (`Has_Cabin` correlates at `+0.32` with `Survived`).
   - *Handling:* Preserve the missingness signal via a binary indicator (`Has_Cabin`) or explicit `"Unknown"` category rather than blindly dropping or filling with mode.

---

### 2. How do you handle categorical variables?

Selection depends on **cardinality** and **whether order is meaningful**:

- **Binary Encoding (`0/1`):** For two-level categories (`Sex`: `male -> 0`, `female -> 1`).
- **Ordinal Encoding (`0, 1, 2, ...`):** Only when categories have a true natural rank (`Low < Medium < High`, or `Pclass`: `1, 2, 3`).
- **One-Hot Encoding (`pd.get_dummies` / `OneHotEncoder`):** For nominal (unordered) features like `Embarked` (`C, Q, S`), `Title`, and `Deck`. Always use `drop_first=True` for linear/logistic models to prevent multicollinearity (dummy variable trap).
- **Frequency / Target Encoding (out-of-fold):** For high-cardinality columns (e.g., thousands of zip codes or `Ticket` prefixes) where one-hot encoding would explode dimensionality.
- **Rare Category Grouping:** Collapse infrequent levels (`Lady`, `Capt`, `Rev`, etc.) into `"Rare"` (as done in `_extract_title`) to prevent overfitting.

---

### 3. What is the difference between normalization and standardization?

| Aspect | Normalization (Min-Max Scaling) | Standardization (Z-Score Scaling) |
| :--- | :--- | :--- |
| **Formula** | $x' = \frac{x - x_{\min}}{x_{\max} - x_{\min}}$ | $x' = \frac{x - \mu}{\sigma}$ |
| **Output Range** | Bounded, typically $[0, 1]$ | Unbounded, centered at $\mu = 0, \sigma = 1$ |
| **Outlier Sensitivity** | **High** — one extreme value squashes all normal points near 0 | **Moderate** — preserves tail separation better |
| **Best Used For** | Bounded inputs (image pixels $[0, 255]$, neural network sigmoid/tanh inputs, bounded features) | Linear/Logistic Regression, SVM, PCA, K-Means, KNN, features roughly bell-shaped |

> **Critical Rule:** Always `.fit()` the scaler on **training data only** and `.transform()` validation/test data to avoid **data leakage**.

---

### 4. How do you detect outliers?

1. **Visualization:** Boxplots (showing $Q_1, Q_3$, whiskers, and fliers), histograms/KDE plots, and scatter plots.
2. **IQR (Interquartile Range) Method (Non-parametric, robust to skew):**
   - $\text{IQR} = Q_3 - Q_1$
   - Outlier if $x < Q_1 - 1.5 \times \text{IQR}$ or $x > Q_3 + 1.5 \times \text{IQR}$.
   - In our Titanic dataset: `Age` had **33 outliers (3.70%)** above `57.75`, and `Fare` had **116 outliers (13.02%)** above `65.63`.
3. **Z-Score / Modified Z-Score (MAD):**
   - Flag $|z| > 3$ for approximately normal distributions, or Modified Z-score using Median Absolute Deviation for skewed data.
4. **Multivariate / ML Methods:** Isolation Forest, Local Outlier Factor (LOF), or DBSCAN for multi-dimensional anomalies.

---

### 5. Why is preprocessing important in ML?

Raw real-world datasets contain missing values, inconsistent text categories, unscaled magnitudes, and noise that break or degrade ML algorithms:
- **Algorithm Compatibility:** Most `scikit-learn` estimators fail on `NaN` values or string columns.
- **Scale Fairness & Convergence:** Without scaling, `Fare` (`0–512`) dominates Euclidean distance over `Pclass` (`1–3`) or `Sex` (`0–1`). In our benchmark, `StandardScaler` boosted **KNN ROC-AUC from 77.87% to 86.64%**.
- **Signal Extraction:** Domain features (`Title`, `Family_Size`, `Has_Cabin`) uncover predictive patterns hidden in raw text (`Name`, `Cabin`).
- **Prevents Garbage-In, Garbage-Out:** Directly improves accuracy, F1-score, convergence speed, and stability.

---

### 6. What is one-hot encoding vs label encoding?

- **Label Encoding** assigns an integer (`0, 1, 2, ...`) to each category in a **single column**.
  - *Pros:* Memory efficient, no column explosion.
  - *Cons:* Introduces a **false ordinal relationship** (e.g., `S=2 > Q=1 > C=0`), misleading linear models, SVMs, and KNN into thinking `S` is "twice" `Q` or `C + S = 2*Q`.
  - *Use for:* Target labels (`y`), truly ordinal features, or tree-based models when cardinality is high.
- **One-Hot Encoding** creates a separate **binary (`0/1`) column** per category.
  - *Pros:* No false ordering assumption; ideal for linear models, neural networks, and distance-based models.
  - *Cons:* Increases dimensionality ("curse of dimensionality") if cardinality is very high.

---

### 7. How do you handle data imbalance?

In Titanic, `Survived` is mildly imbalanced (**61.62% Not Survived vs 38.38% Survived**). For mild-to-severe imbalance:

1. **Evaluation Metrics First:** Never rely solely on Accuracy — use **ROC-AUC, PR-AUC, F1-score, Precision, and Recall**.
2. **Stratified Splitting:** Always use `StratifiedKFold` or `train_test_split(..., stratify=y)` so class ratios stay consistent across folds.
3. **Algorithm-Level:** Use `class_weight="balanced"` (Logistic Regression, Random Forest, SVM) or `scale_pos_weight` (XGBoost) to penalize minority-class errors more heavily.
4. **Data-Level Resampling (Training Fold Only!):**
   - Oversampling minority class (**SMOTE**, ADASYN, RandomOverSampler) — strictly *inside* each CV training fold to avoid synthetic data leaking into validation.
   - Undersampling majority class (`RandomUnderSampler`, Tomek Links).
5. **Threshold Tuning:** Adjust the decision probability threshold (instead of defaulting to `0.50`) based on Precision-Recall trade-offs.

---

### 8. Can preprocessing affect model accuracy?

**Yes — dramatically.** Our 5-fold Stratified Cross-Validation benchmark on the Titanic dataset proves it empirically:

| Pipeline Stage | LogisticRegression (Acc / ROC-AUC) | KNN k=7 (Acc / ROC-AUC) | RandomForest (Acc / ROC-AUC) |
| :--- | :---: | :---: | :---: |
| **1. Minimal Raw (Numeric Only)** | 69.70% / 72.58% | 67.90% / 72.24% | 73.40% / 77.35% |
| **2. Cleaned + Encoded (Unscaled)** | 82.94% / 87.22% | 73.73% / 77.87% | 83.05% / 87.26% |
| **3. Full Pipeline (+ StandardScaler)** | 82.94% / 87.28% | **81.48% / 86.64%** | 82.94% / 87.26% |
| **4. Full Pipeline (+ IQR Outlier Removal)** | 81.14% / 86.04% | 79.91% / 86.14% | 82.83% / 86.90% |

**Key Takeaways:**
1. Smart imputation + categorical encoding + feature engineering lifted LogisticRegression ROC-AUC by **+14.70 percentage points** (`72.58% -> 87.28%`).
2. Feature scaling lifted distance-based KNN accuracy by **+7.75 pp** (`73.73% -> 81.48%`) and ROC-AUC by **+8.77 pp** (`77.87% -> 86.64%`), while tree-based RandomForest remained invariant to monotonic scaling.
3. **Domain nuance on outlier removal:** Dropping statistical `Fare` outliers (`> 65.63`) removed 140 rows (mostly legitimate 1st-class passengers), slightly lowering generalization on the full validation set (`87.28% -> 86.04%` AUC). Always validate whether extreme values are **errors** or **meaningful signal**!
