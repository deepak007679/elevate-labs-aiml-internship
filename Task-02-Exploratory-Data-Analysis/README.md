# Task 2: Exploratory Data Analysis (Titanic Dataset)

Exploratory Data Analysis for the Elevate Labs AI & ML Internship (Task 2) using **Pandas**, **Matplotlib**, **Seaborn**, and **Plotly**.

## What This Project Covers

- **Summary statistics:** Mean, median, standard deviation, quartiles, skewness, and missing-value audit on the 891-row Titanic dataset.
- **Distributions & outliers:** Histograms with KDE/mean/median markers and boxplots with IQR checks for numeric features (`Age`, `Fare`, `SibSp`, `Parch`).
- **Feature relationships:** Pearson and Spearman correlation matrices alongside a Seaborn pairplot colored by survival outcome.
- **Patterns & data quirks:** Survival trends across sex, passenger class, age, and family size, plus anomalies found during inspection (zero fares, shared ticket pricing, and non-random `Cabin` missingness).
- **Interactive charts:** Plotly scatter and sunburst HTML plots saved under `plots/`.

## Key Findings

1. **Missing values are concentrated in three columns:** `Cabin` is missing in 687 rows (77.10%), `Age` in 177 rows (19.87%), and `Embarked` in 2 rows (0.22%). `Cabin` missingness tracks class closely (18.52% missing in 1st class vs. 97.56% in 3rd class).
2. **Skewness and outliers:** `Fare` is strongly right-skewed (skew = 4.79, mean = 32.20 vs. median = 14.45), with 116 tickets above the upper IQR fence (65.63) reaching up to 512.33. `Age` is only mildly skewed (mean = 29.70, median = 28.00, skew = 0.39).
3. **Why IQR needs context:** Because `Parch` has both Q1 and Q3 equal to 0 (IQR = 0), a mechanical IQR rule flags all 213 non-zero rows (23.9%) even though traveling with 1 or 2 relatives is normal.
4. **Survival drivers:** Overall survival is 38.38%. Female passengers survived at 74.20% compared to 18.89% for males, and 1st-class survival (62.96%) was more than double 3rd-class survival (24.24%). Small families (2 to 4 members) had higher survival (55% to 72%) than solo travelers (30%) or large families (5+ members).
5. **Data quirks discovered:**
   - **15 passengers have `Fare = 0`:** All 15 are adult males who boarded at Southampton, including shipbuilder Thomas Andrews Jr.
   - **Shared ticket fares:** 134 ticket numbers appear multiple times, and `Fare` reflects the total ticket price duplicated across passengers on that ticket (for example, `PC 17755` appears on 3 rows, each listing `512.33`).

## Visual Highlights

### Feature Distributions & Outliers

![Numeric Histograms](plots/02_numeric_histograms.png)

![Numeric Boxplots](plots/03_numeric_boxplots.png)

### Correlations & Subgroup Survival Patterns

![Correlation Heatmaps](plots/04_correlation_heatmap.png)

![Subgroup Survival Patterns](plots/06_subgroup_patterns.png)

## Repository Structure

```text
Task-02-Exploratory-Data-Analysis/
├── data/
│   └── titanic.csv
├── notebooks/
│   └── titanic_eda.ipynb              # Full executed EDA notebook
├── plots/
│   ├── 01_missing_and_target.png
│   ├── 02_numeric_histograms.png
│   ├── 03_numeric_boxplots.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_pairplot.png
│   ├── 06_subgroup_patterns.png
│   ├── interactive_age_fare.html      # Interactive Plotly scatter + box
│   └── interactive_survival_sunburst.html
├── eda.py                             # Standalone script to regenerate stats & charts
├── interview_questions.md             # Notes for the Task 2 interview questions
├── requirements.txt
└── README.md
```

## How to Run

```bash
pip install -r requirements.txt
python eda.py
```

To explore the interactive notebook and Plotly charts, open `notebooks/titanic_eda.ipynb` in Jupyter or VS Code, or open the `.html` files inside `plots/` directly in a browser.
