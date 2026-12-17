# Elevate Labs — AI & ML Internship Tasks

A structured collection of all Elevate Labs AI & ML Internship tasks, organized sequentially with clean modular code, visualizations, notebooks, tests, and interview preparation notes.

---

## Tasks Index

| # | Task | Folder | Key Highlights | Status |
| :---: | :--- | :--- | :--- | :---: |
| **01** | **Data Cleaning & Preprocessing** | [`Task-01-Data-Cleaning-and-Preprocessing`](Task-01-Data-Cleaning-and-Preprocessing/) | Titanic dataset (`891 × 12`), group-wise median imputation, `Cabin` signal extraction, one-hot encoding, IQR outlier boxplots & removal, `StandardScaler` vs `MinMaxScaler`, 5-fold Stratified CV benchmark (+14.7 pp ROC-AUC gain), `pytest` suite & Interview Q&A | Completed |
| **02** | **Exploratory Data Analysis (EDA)** | [`Task-02-Exploratory-Data-Analysis`](Task-02-Exploratory-Data-Analysis/) | Titanic dataset (`891` rows), summary stats, histograms & IQR boxplots, Pearson/Spearman correlation heatmaps, pairplot, subgroup survival patterns, interactive Plotly charts & Interview Q&A | Completed |
| **03** | **Simple & Multiple Linear Regression** | [`Task-03-Linear-Regression`](Task-03-Linear-Regression/) | Housing Prices dataset (`545 × 13`), binary & one-hot encoding, 80/20 split, simple vs. 13-feature multiple regression (Test R² `0.2729` → `0.6529`), VIF check, residual diagnostics & Interview Q&A | Completed |
| **04** | **Binary Classification with Logistic Regression** | [`Task-04-Logistic-Regression`](Task-04-Logistic-Regression/) | Breast Cancer Wisconsin dataset (`569 × 30`), stratified 80/20 split & leakage-free scaling, 5-fold CV (`ROC-AUC = 0.9953`), sigmoid/logit analysis, threshold tuning (`0.50` → `0.30`), ROC/PR curves & Interview Q&A | Completed |
| **05** | **Decision Trees & Random Forests** | [`Task-05-Decision-Trees-and-Random-Forests`](Task-05-Decision-Trees-and-Random-Forests/) | UCI Heart Disease dataset (`302` unique rows), depth & `ccp_alpha` pruning analysis, Graphviz `.dot` & tree visualization, Random Forest (`OOB = 84.23%`, Test Acc `81.97%`), Gini MDI vs. Permutation Importance, 5-fold CV (`ROC-AUC = 0.9113`) & Interview Q&A | Completed |

---

## Repository Structure

```text
elevate-labs-aiml-internship/
├── README.md
├── .gitignore
├── Task-01-Data-Cleaning-and-Preprocessing/
│   ├── README.md
│   ├── INTERVIEW_QA.md
│   ├── main.py
│   ├── requirements.txt
│   ├── assets/plots/
│   ├── data/
│   ├── notebooks/
│   ├── src/
│   └── tests/
├── Task-02-Exploratory-Data-Analysis/
│   ├── README.md
│   ├── interview_questions.md
│   ├── eda.py
│   ├── requirements.txt
│   ├── data/
│   ├── notebooks/
│   └── plots/
├── Task-03-Linear-Regression/
│   ├── README.md
│   ├── interview_questions.md
│   ├── regression.py
│   ├── requirements.txt
│   ├── data/
│   ├── notebooks/
│   └── plots/
├── Task-04-Logistic-Regression/
│   ├── README.md
│   ├── interview_questions.md
│   ├── classification.py
│   ├── requirements.txt
│   ├── data/
│   ├── notebooks/
│   └── plots/
└── Task-05-Decision-Trees-and-Random-Forests/
    ├── README.md
    ├── interview_questions.md
    ├── tree_models.py
    ├── requirements.txt
    ├── data/
    ├── notebooks/
    └── plots/
```
