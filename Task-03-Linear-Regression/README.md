# Task 3: Simple & Multiple Linear Regression (House Price Prediction)

Implementation and analysis of simple and multiple linear regression on the Housing Prices dataset for the Elevate Labs AI & ML Internship (Task 3), built with **Scikit-learn**, **Pandas**, **Matplotlib**, and **Seaborn**.

## What This Project Covers

- **Data preprocessing:** Audited 545 property records (13 columns, 0 missing values, 0 duplicates), converted six `yes`/`no` amenity columns (`mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`) to `1`/`0`, and one-hot encoded `furnishingstatus` with `drop_first=True` (`furnished` as baseline).
- **Train-test split:** Used a fixed 80/20 split (`436` train / `109` test, `random_state=42`) shared across both models for an apples-to-apples comparison.
- **Simple Linear Regression (`price ~ area`):** Baseline single-feature fit, regression line plot, and slope/intercept interpretation.
- **Multiple Linear Regression (`price ~ all 13 encoded features`):** Full-feature fit, evaluation with MAE, MSE, RMSE, R², Adjusted R², and 5-fold cross-validation.
- **Model interpretation & diagnostics:** Raw vs. standardized coefficient comparison, Variance Inflation Factor (VIF) multicollinearity check, and residual plots.

## Model Results (Test Set, n = 109)

| Model | MAE | RMSE | R² | Adjusted R² | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Simple Linear Regression (`area` only) | 1,474,748 | 1,917,104 | 0.2729 | 0.2661 | 0.2262 ± 0.1447 |
| Multiple Linear Regression (13 features) | 970,043 | 1,324,507 | 0.6529 | 0.6054 | 0.6324 ± 0.0737 |

## Key Findings

1. **Adding structural and amenity features more than doubles R²:** Test R² jumps from `0.2729` (area alone) to `0.6529` with all 13 features, cutting test MAE by 34.2% (from `1.47M` to `0.97M`).
2. **Why `area`'s slope drops from 425.73 to 235.97:** In simple regression, `area` absorbs the price effect of larger homes having more bathrooms, stories, and air conditioning. Once those predictors are controlled for in multiple regression, each additional sq. ft. adds `235.97` on average rather than `425.73`.
3. **Raw vs. standardized importance:** `bathrooms` has the largest raw coefficient (`+1,094,445` per bathroom) while `area` looks tiny (`+235.97` per sq. ft.) purely due to unit scale. After standardizing predictors (`StandardScaler`), `bathrooms` (`+5.22L` per 1 SD) and `area` (`+5.20L` per 1 SD) have nearly identical impact, followed by `airconditioning` (`+3.65L`) and `stories` (`+3.49L`).
4. **Low multicollinearity:** Variance Inflation Factors across all 13 predictors stay between `1.042` (`hotwaterheating`) and `1.674` (`furnishingstatus_unfurnished`), well below the standard threshold of 5.
5. **Residual check:** Test errors cluster mostly within ±1.5M of zero, though a few luxury properties show large positive residuals (up to `+5.3M`, residual skew = `1.18`), reflecting the right-skewed price distribution (`skew = 1.21`).

## Visual Highlights

### Simple Regression Line (`price ~ area`)

![Simple Linear Regression](plots/02_simple_regression_line.png)

### Actual vs. Predicted Prices & Residual Diagnostics

![Actual vs Predicted](plots/03_multiple_actual_vs_predicted.png)

![Residual Diagnostics](plots/04_residual_diagnostics.png)

### Feature Coefficients (Raw vs. Standardized)

![Feature Coefficients](plots/05_feature_coefficients.png)

## Repository Structure

```text
Task-03-Linear-Regression/
├── data/
│   └── Housing.csv
├── notebooks/
│   └── house_price_regression.ipynb   # Executed walkthrough notebook
├── plots/
│   ├── 01_eda_and_correlations.png
│   ├── 02_simple_regression_line.png
│   ├── 03_multiple_actual_vs_predicted.png
│   ├── 04_residual_diagnostics.png
│   └── 05_feature_coefficients.png
├── regression.py                      # Reproducible script for metrics & plots
├── interview_questions.md             # Answers to Task 3 interview questions
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python regression.py
```

To step through the analysis interactively, open `notebooks/house_price_regression.ipynb` in Jupyter or VS Code.
