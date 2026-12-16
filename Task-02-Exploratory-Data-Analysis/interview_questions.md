# Task 2 Interview Questions & Notes

Concise answers to the Task 2 EDA interview questions, grounded in what came up during the Titanic analysis.

### 1. What is the purpose of EDA?
Exploratory Data Analysis (EDA) is the step where you inspect a dataset before jumping into modeling. The main goal is to understand what the data actually looks like: feature types, missing values, distributions, outliers, relationships with the target variable, and data quality quirks. Good EDA prevents feeding flawed assumptions into a model and helps you pick the right cleaning, feature engineering, and algorithm choices.

### 2. How do boxplots help in understanding a dataset?
A boxplot gives a compact five-number summary at a glance: minimum (within the whisker), Q1 (25th percentile), median (50th percentile), Q3 (75th percentile), and maximum (within the whisker), along with potential outlier points beyond `1.5 x IQR`. It makes skewness easy to spot (for example, `Fare` has its median squeezed toward the bottom of the box with a long tail of points extending past 500) and works well for comparing spread across groups, such as `Fare` across passenger classes.

### 3. What is correlation and why is it useful?
Correlation measures the strength and direction of a relationship between two numeric variables on a `-1` to `+1` scale.
- **Pearson correlation** captures linear relationships (e.g., `Pclass` vs. `Fare` = `-0.55`).
- **Spearman correlation** measures monotonic rank relationships, which is helpful when variables are skewed (the same `Pclass` vs. `Fare` link jumps to `-0.69` under Spearman).
It helps identify which features carry signal for the target and reveals redundant features before training. Note that correlation does not prove causation and only catches linear or monotonic trends.

### 4. How do you detect skewness in data?
You can spot skewness both visually and numerically:
- **Visually:** Histograms with KDE curves (long right tail vs. left tail), boxplots (median shifted off-center and one whisker much longer), or Q-Q plots.
- **Numerically:** Comparing mean vs. median (when mean > median, data is usually right-skewed, like `Fare` with mean `32.20` vs. median `14.45`) and calculating `.skew()` in Pandas (`Fare = 4.79`, `SibSp = 3.70`, `Age = 0.39`).

### 5. What is multicollinearity?
Multicollinearity happens when two or more input features are strongly correlated with each other, meaning they carry overlapping information. It does not usually hurt tree-based models much in terms of prediction accuracy, but it makes linear and logistic regression coefficients unstable, inflates standard errors, and makes feature importance harder to interpret. You check for it using correlation heatmaps and Variance Inflation Factor (VIF).

### 6. What tools do you use for EDA?
- **Pandas & NumPy:** Loading data, checking shapes/dtypes, computing summary stats, skewness, groupby aggregations, and missing-value counts.
- **Matplotlib & Seaborn:** Histograms, KDEs, boxplots, pairplots, and correlation heatmaps for quick visual inspection.
- **Plotly:** Interactive scatter plots, marginal boxplots, and hierarchical breakdowns where hovering over individual records helps inspect outliers.

### 7. Can you explain a time when EDA helped you find a problem?
While exploring the Titanic dataset, two issues stood out that summary stats alone would miss:
1. Checking the `Fare` distribution showed 15 rows with `Fare = 0` and several shared ticket numbers (`PC 17755` appeared 3 times, each showing `512.33`). That revealed `Fare` stores the total ticket-group fare rather than the per-passenger price, which would distort per-person fare features if left unadjusted.
2. Looking at `Parch`'s boxplot showed `Q1 = 0` and `Q3 = 0` (`IQR = 0`). Running an automated IQR outlier filter without checking the plot first would have flagged 23.9% of passengers as outliers simply because they traveled with family.

### 8. What is the role of visualization in ML?
Visualization turns raw tables into patterns you can actually verify with your own eyes:
- **Before modeling:** Reveals class imbalance, skewed distributions that need transforms (like log scaling), unexpected clusters, and data errors.
- **During feature engineering:** Shows non-linear relationships and interaction effects (such as `Sex` combined with `Pclass` on Titanic survival).
- **After modeling:** Helps diagnose errors and communicate results clearly using ROC/PR curves, confusion matrices, residual plots, and feature importance charts.
