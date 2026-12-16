# Task 3 Interview Questions & Notes

Short, practical answers to the Task 3 linear regression interview questions, grounded in the Housing Prices analysis.

### 1. What assumptions does linear regression make?
Ordinary Least Squares (OLS) linear regression relies on five main assumptions:
- **Linearity:** The target has a linear relationship with the predictors (or transformed predictors).
- **Independence of errors:** Observations and their residuals are independent of one another (no autocorrelation).
- **Homoscedasticity:** Residuals have roughly constant variance across all predicted values.
- **Normality of residuals:** Errors are approximately normally distributed (mainly matters for confidence intervals and hypothesis tests on small samples).
- **No perfect multicollinearity:** Input features are not exact linear combinations of each other.

### 2. How do you interpret the coefficients?
Each coefficient shows the expected change in the target for a 1-unit increase in that feature **while holding all other features constant**.
- In the simple model (`price ~ area`), the slope `425.73` means each extra sq. ft. is associated with `+425.73` in price on average.
- In the multiple model, `area`'s coefficient drops to `235.97` because `bathrooms`, `stories`, and `airconditioning` are now held fixed.
- For dummy variables, the coefficient is relative to the dropped baseline: `furnishingstatus_unfurnished = -413,645` means unfurnished homes sell for about `4.14L` less than comparable `furnished` homes.
- Because raw units vary wildly (`1` sq. ft. vs. `1` bathroom), standardized coefficients (`Std_Beta`) are better for comparing relative feature strength.

### 3. What is R² score and its significance?
R² (coefficient of determination) measures the proportion of variance in the target variable explained by the model:
`R² = 1 - (SS_res / SS_tot)`
An R² of `0` means the model does no better than predicting the mean target value, and `1` means exact predictions. In our Housing run, switching from `area` alone (`R² = 0.2729`) to all 13 features (`R² = 0.6529`) shows the extra features explain an additional 38% of price variance on unseen test homes. Because regular R² never decreases when you add columns, **Adjusted R²** (`0.6054` on test) is useful in multiple regression to penalize uninformative features.

### 4. When would you prefer MSE over MAE?
- **MSE (Mean Squared Error)** squares each error before averaging, so large mistakes get penalized heavily. Use MSE (or its square-root version, **RMSE**) when big errors are disproportionately costly — for instance, missing a luxury home's price by 4M is much worse than missing four homes by 1M each.
- **MAE (Mean Absolute Error)** treats every unit of error linearly (`970,043` on our test set), making it easier to explain in original currency units and less sensitive to a handful of extreme outliers.

### 5. How do you detect multicollinearity?
Two standard ways:
1. **Correlation matrix / heatmap:** Quickly spots strong pairwise linear correlations between predictors (e.g., `bedrooms` and `stories` at `0.41`).
2. **Variance Inflation Factor (VIF):** Measures how well each feature can be predicted from all other features combined (`VIF = 1 / (1 - R²_j)`). A VIF of `1` means zero collinearity, while values above `5` or `10` signal problematic redundancy. In our dataset, using `drop_first=True` kept all VIFs between `1.042` and `1.674`.

### 6. What is the difference between simple and multiple regression?
- **Simple linear regression** models the relationship between one input feature and a continuous target (`y = b0 + b1*x`), fitting a straight line (`price ~ area`).
- **Multiple linear regression** uses two or more input features (`y = b0 + b1*x1 + b2*x2 + ... + bn*xn`), fitting a hyperplane and estimating each feature's partial effect after controlling for the others.

### 7. Can linear regression be used for classification?
Technically you can fit it to `0`/`1` labels and apply a cutoff like `0.5`, but it is a poor fit for classification:
- Predicted values are unbounded and can fall below `0` or above `1`, so they cannot be interpreted as valid probabilities.
- Extreme feature values pull the fitted line away from the decision boundary, distorting classification accuracy.
**Logistic regression** solves this by passing the linear combination through a sigmoid function to keep outputs between `0` and `1` and optimizing log-loss instead of squared error.

### 8. What happens if you violate regression assumptions?
- **Non-linearity:** Predictions are systematically biased (underfitting curved relationships).
- **Heteroscedasticity (non-constant error variance):** OLS coefficients remain unbiased, but standard errors become unreliable, making p-values and confidence intervals misleading (visible mildly in our residual plot for high-priced homes).
- **Severe multicollinearity:** Coefficients become unstable with large variances and counterintuitive signs, even if overall R² still looks decent.
- **Non-normal or skewed residuals:** Reduces efficiency and distorts small-sample inference; applying a log transform to a skewed target (like `log(price)`) often helps.
