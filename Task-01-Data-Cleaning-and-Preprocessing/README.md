# Task 1: Data Cleaning & Preprocessing — Titanic ML Pipeline

**Elevate Labs — AI & ML Internship (Task 1)**

An end-to-end, modular, and leak-free data cleaning and preprocessing pipeline built on the Titanic dataset (`891 × 12`). Beyond completing every checklist requirement (null audit, imputation, encoding, scaling, IQR outlier boxplots & removal), this repository includes **automated unit tests** and a **5-fold Stratified Cross-Validation benchmark** quantifying how each preprocessing stage affects real ML models (`LogisticRegression`, `KNN`, `RandomForest`).

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Raw CSV (891 × 12)"] --> B["1. Audit & EDA"]
    B --> C["2. Smart Imputation<br/>(Age by Pclass+Sex, Embarked Mode,<br/>Cabin -> Has_Cabin + Deck)"]
    C --> D["3. Feature Engineering & Encoding<br/>(Title, Family_Size, Is_Alone,<br/>Binary & One-Hot drop_first)"]
    D --> E["4. IQR Outlier Detection<br/>& Boxplot Removal (891 -> 751)"]
    E --> F["5. Feature Scaling<br/>(StandardScaler vs MinMaxScaler)"]
    D --> G["6. Leak-Free 5-Fold CV<br/>Model Impact Benchmark"]
    F --> G
```

---

## Key Highlights & Results

### 1. Data Quality Audit (`data/raw/titanic.csv`)
- **Shape:** `891 rows × 12 columns` | **Duplicates:** `0`
- **Missing Values:**
  - `Cabin`: **687 (77.10%)** — preserved missingness signal via `Has_Cabin` + `Deck` instead of blindly dropping or filling with mode.
  - `Age`: **177 (19.87%)** — imputed using group-wise median by `(Pclass, Sex)` rather than a single global median.
  - `Embarked`: **2 (0.22%)** — imputed with mode (`"S"`).
- **Class Balance (`Survived`):** `549 (61.62%)` Did Not Survive vs `342 (38.38%)` Survived.

![Missing Values Analysis](assets/plots/01_missing_values_analysis.png)

![Exploratory Data Analysis](assets/plots/02_eda_target_and_distributions.png)

---

### 2. Outlier Detection & Removal (IQR Method)
Using $1.5 \times \text{IQR}$ on continuous features:

| Feature | Q1 | Q3 | IQR | Lower Bound | Upper Bound | Outliers Removed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Age` | 21.50 | 36.00 | 14.50 | -0.25 | 57.75 | **33 (3.70%)** |
| `Fare` | 7.91 | 31.00 | 23.09 | -26.72 | 65.63 | **116 (13.02%)** |

- **Combined rows retained after IQR removal:** `891 -> 751` (`140` outlier rows removed).

![Outliers Before and After](assets/plots/03_outliers_before_after_boxplots.png)

---

### 3. Feature Scaling Comparison (`StandardScaler` vs `MinMaxScaler`)
Compared **Standardization** ($\mu = 0, \sigma = 1$) and **Normalization** ($[0, 1]$) side-by-side on cleaned numerical features (`Age`, `Fare`, `Family_Size`).

![Feature Scaling Comparison](assets/plots/04_scaling_comparison.png)

---

### 4. Empirical Impact on ML Models (5-Fold Stratified CV — Leak-Free)
All imputers, encoders, and scalers were fitted **strictly inside each training fold** to prevent data leakage:

| Pipeline Stage | LogisticRegression<br>(Acc / F1 / ROC-AUC) | KNN (k=7)<br>(Acc / F1 / ROC-AUC) | RandomForest<br>(Acc / F1 / ROC-AUC) |
| :--- | :---: | :---: | :---: |
| **1. Minimal Raw (Numeric Only)** | 69.70% / 52.71% / 72.58% | 67.90% / 57.17% / 72.24% | 73.40% / 59.01% / 77.35% |
| **2. Cleaned + Encoded (Unscaled)** | 82.94% / 77.17% / 87.22% | 73.73% / 64.11% / 77.87% | **83.05%** / 76.73% / **87.26%** |
| **3. Full Pipeline (+ StandardScaler)** | **82.94% / 77.17% / 87.28%** | **81.48% / 74.25% / 86.64%** | 82.94% / 76.54% / 87.26% |
| **4. Full Pipeline (+ IQR Outlier Removal)** | 81.14% / 75.63% / 86.04% | 79.91% / 72.66% / 86.14% | 82.83% / **77.33%** / 86.90% |

**Insights:**
- **Encoding & Imputation** boosted Logistic Regression ROC-AUC by **+14.70 percentage points** (`72.58% -> 87.28%`).
- **Feature Scaling** boosted distance-based **KNN (k=7)** accuracy by **+7.75 pp** (`73.73% -> 81.48%`) and ROC-AUC by **+8.77 pp** (`77.87% -> 86.64%`), while tree-based Random Forest remained scale-invariant.
- **Domain Takeaway on Outliers:** In Titanic, high `Fare` values (`> 65.63`) represent genuine 1st-class passengers with high survival rates rather than sensor noise — demonstrating why statistical outlier removal should always be validated against domain context.

![Correlation and Model Impact](assets/plots/05_correlation_and_model_impact.png)

---

## Project Structure

```text
elevate-labs-task1-data-cleaning/
├── assets/
│   └── plots/                          # Generated high-DPI charts (for GitHub & reports)
├── data/
│   ├── raw/titanic.csv                 # Original raw Titanic dataset (891 × 12)
│   └── processed/                      # Cleaned, outlier-filtered & scaled CSV exports + JSON audit
├── notebooks/
│   └── 01_data_cleaning_and_preprocessing.ipynb  # Interactive step-by-step walkthrough
├── src/
│   ├── __init__.py
│   ├── preprocess.py                   # Modular cleaning, encoding, IQR & scaling functions
│   ├── benchmark.py                    # Leak-free 5-fold Stratified CV benchmark
│   └── visualize.py                    # Publication-quality Matplotlib/Seaborn plots
├── tests/
│   └── test_preprocess.py              # Pytest unit tests verifying invariants
├── INTERVIEW_QA.md                     # Answers to all 8 Elevate Labs interview questions
├── main.py                             # End-to-end CLI runner
├── requirements.txt
└── README.md
```

---

## How to Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full preprocessing pipeline, benchmark, and plot generation
python main.py

# 3. Run automated unit tests
python -m pytest -v
```

---

## Interview Questions Covered
Full detailed answers with Titanic examples are available in [`INTERVIEW_QA.md`](INTERVIEW_QA.md):
1. What are the different types of missing data? (`MCAR`, `MAR`, `MNAR`)
2. How do you handle categorical variables?
3. What is the difference between normalization and standardization?
4. How do you detect outliers?
5. Why is preprocessing important in ML?
6. What is one-hot encoding vs label encoding?
7. How do you handle data imbalance?
8. Can preprocessing affect model accuracy?
