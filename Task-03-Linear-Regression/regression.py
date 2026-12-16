"""
Simple & Multiple Linear Regression on the Housing Prices dataset.

Performs preprocessing, 80/20 train-test splitting, model fitting with
scikit-learn, MAE/MSE/RMSE/R2 evaluation, multicollinearity (VIF) checks,
residual diagnostics, and exports clean charts into plots/.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Housing.csv"
PLOTS_DIR = BASE_DIR / "plots"

BINARY_COLS = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea",
]


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def load_and_preprocess(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw Housing.csv and return (raw_df, encoded_df)."""
    raw_df = pd.read_csv(path)
    df = raw_df.copy()

    # Map yes/no flags to 1/0
    for col in BINARY_COLS:
        df[col] = df[col].map({"yes": 1, "no": 0})

    # One-hot encode furnishingstatus, dropping 'furnished' as the reference baseline
    df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True, dtype=int)
    return raw_df, df


def compute_metrics(y_true: pd.Series, y_pred: np.ndarray, n_features: int) -> dict[str, float]:
    """Compute MAE, MSE, RMSE, R2, and Adjusted R2."""
    n = len(y_true)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - n_features - 1)
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Adj_R2": adj_r2,
    }


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor for each predictor using OLS R2."""
    vif_rows = []
    for col in X.columns:
        other_cols = [c for c in X.columns if c != col]
        reg = LinearRegression().fit(X[other_cols], X[col])
        r2_j = reg.score(X[other_cols], X[col])
        vif = 1.0 / (1.0 - r2_j) if r2_j < 1.0 else np.inf
        vif_rows.append({"Feature": col, "VIF": vif})
    return pd.DataFrame(vif_rows).sort_values("VIF", ascending=False).reset_index(drop=True)


def plot_eda_and_correlations(raw_df: pd.DataFrame, encoded_df: pd.DataFrame) -> None:
    """Save price distribution and numeric correlation heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Target price distribution
    price_millions = raw_df["price"] / 1e6
    sns.histplot(price_millions, bins=28, kde=True, ax=axes[0], color="#4C72B0", alpha=0.75)
    axes[0].axvline(price_millions.mean(), color="#d62728", linestyle="--", linewidth=1.5,
                    label=f"Mean: {price_millions.mean():.2f}M")
    axes[0].axvline(price_millions.median(), color="#2ca02c", linestyle="-.", linewidth=1.5,
                    label=f"Median: {price_millions.median():.2f}M")
    axes[0].set_title(f"House Price Distribution (skew = {raw_df['price'].skew():.2f})")
    axes[0].set_xlabel("Price (Millions)")
    axes[0].set_ylabel("Count")
    axes[0].legend(frameon=True)

    # Right: Correlation with price and key features
    corr_cols = ["price", "area", "bathrooms", "airconditioning", "stories", "bedrooms", "parking", "prefarea"]
    corr = encoded_df[corr_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=axes[1],
        cbar_kws={"shrink": 0.8},
    )
    axes[1].set_title("Correlation Matrix (Top Price Predictors)")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_and_correlations.png", bbox_inches="tight")
    plt.close(fig)


def plot_simple_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model: LinearRegression,
    test_metrics: dict[str, float],
) -> None:
    """Plot simple linear regression line (price vs area) on train & test points."""
    fig, ax = plt.subplots(figsize=(9.5, 6))

    ax.scatter(X_train["area"], y_train / 1e6, color="#4C72B0", alpha=0.55, s=38, label="Train data")
    ax.scatter(X_test["area"], y_test / 1e6, color="#DD8452", alpha=0.85, s=48, edgecolor="white",
               linewidth=0.6, label="Test data")

    x_line = np.linspace(X_train["area"].min(), X_train["area"].max(), 200).reshape(-1, 1)
    y_line = model.predict(pd.DataFrame(x_line, columns=["area"])) / 1e6
    ax.plot(x_line, y_line, color="#c44e52", linewidth=2.3, label="Fitted regression line")

    slope = model.coef_[0]
    intercept = model.intercept_
    eq_text = (
        f"price = {slope:,.2f} * area + {intercept:,.0f}\n"
        f"Test R² = {test_metrics['R2']:.4f} | Test MAE = {test_metrics['MAE']:,.0f}"
    )
    ax.text(
        0.03,
        0.95,
        eq_text,
        transform=ax.transAxes,
        va="top",
        fontsize=9.5,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )

    ax.set_title("Simple Linear Regression: Price vs. Area")
    ax.set_xlabel("Area (sq. ft.)")
    ax.set_ylabel("Price (Millions)")
    ax.legend(loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_simple_regression_line.png", bbox_inches="tight")
    plt.close(fig)


def plot_actual_vs_predicted(
    y_test: pd.Series,
    y_pred_simple: np.ndarray,
    y_pred_multi: np.ndarray,
    simple_r2: float,
    multi_r2: float,
) -> None:
    """Compare Actual vs Predicted prices for Simple and Multiple Linear Regression."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharex=True, sharey=True)

    y_actual_m = y_test / 1e6
    lims = [min(y_actual_m.min(), (y_pred_multi / 1e6).min()) * 0.9,
            max(y_actual_m.max(), (y_pred_multi / 1e6).max()) * 1.05]

    configs = [
        (axes[0], y_pred_simple / 1e6, f"Simple Linear Regression (Test R² = {simple_r2:.3f})", "#4C72B0"),
        (axes[1], y_pred_multi / 1e6, f"Multiple Linear Regression (Test R² = {multi_r2:.3f})", "#55A868"),
    ]

    for ax, pred_m, title, color in configs:
        ax.scatter(y_actual_m, pred_m, color=color, alpha=0.72, s=45, edgecolor="white", linewidth=0.5)
        ax.plot(lims, lims, color="#333333", linestyle="--", linewidth=1.4, label="Ideal fit (y = x)")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title)
        ax.set_xlabel("Actual Price (Millions)")
        ax.set_ylabel("Predicted Price (Millions)")
        ax.legend(loc="upper left", frameon=True)

    plt.suptitle("Actual vs. Predicted House Prices (Test Set, n = 109)", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_multiple_actual_vs_predicted.png", bbox_inches="tight")
    plt.close(fig)


def plot_residual_diagnostics(y_test: pd.Series, y_pred_multi: np.ndarray) -> None:
    """Plot residuals vs predicted values and residual distribution for Multiple LR."""
    residuals = (y_test - y_pred_multi) / 1e6
    fitted = y_pred_multi / 1e6

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Residuals vs Fitted
    axes[0].scatter(fitted, residuals, color="#4C72B0", alpha=0.75, s=42, edgecolor="white", linewidth=0.5)
    axes[0].axhline(0, color="#c44e52", linestyle="--", linewidth=1.5)
    axes[0].set_title("Residuals vs. Fitted Values (Test Set)")
    axes[0].set_xlabel("Predicted Price (Millions)")
    axes[0].set_ylabel("Residual: Actual - Predicted (Millions)")

    # Right: Residual histogram + KDE
    sns.histplot(residuals, bins=20, kde=True, ax=axes[1], color="#55A868", alpha=0.75)
    axes[1].axvline(0, color="#c44e52", linestyle="--", linewidth=1.5, label="Zero error")
    axes[1].axvline(residuals.mean(), color="#333333", linestyle=":", linewidth=1.4,
                    label=f"Mean: {residuals.mean():.3f}M")
    axes[1].set_title(f"Residual Distribution (skew = {residuals.skew():.2f})")
    axes[1].set_xlabel("Residual (Millions)")
    axes[1].set_ylabel("Count")
    axes[1].legend(frameon=True)

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)


def plot_coefficients(coef_df: pd.DataFrame) -> None:
    """Plot raw and standardized regression coefficients side by side."""
    ordered = coef_df.sort_values("Std_Beta", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)

    raw_vals = ordered["Raw_Coef"] / 1e5
    colors_raw = ["#c44e52" if v < 0 else "#4C72B0" for v in ordered["Raw_Coef"]]
    bars_raw = axes[0].barh(ordered["Feature"], raw_vals, color=colors_raw)
    axes[0].axvline(0, color="#333333", linewidth=1)
    axes[0].set_xlim(-6.2, 13.5)
    axes[0].set_title("Raw Coefficients (Price Change in 100k per Unit)")
    axes[0].set_xlabel("Coefficient (100k units)")
    for bar, raw_val, feat in zip(bars_raw, ordered["Raw_Coef"], ordered["Feature"]):
        w = bar.get_width()
        label = f" +{raw_val:.0f}/sqft" if feat == "area" else f" {raw_val / 1e5:+.2f}L"
        offset = 0.15 if w >= 0 else -0.15
        ha = "left" if w >= 0 else "right"
        axes[0].text(w + offset, bar.get_y() + bar.get_height() / 2, label.strip(),
                     va="center", ha=ha, fontsize=8.3, color="#222222")

    std_vals = ordered["Std_Beta"] / 1e5
    colors_std = ["#c44e52" if v < 0 else "#55A868" for v in ordered["Std_Beta"]]
    bars_std = axes[1].barh(ordered["Feature"], std_vals, color=colors_std)
    axes[1].axvline(0, color="#333333", linewidth=1)
    axes[1].set_xlim(-3.2, 6.5)
    axes[1].set_title("Standardized Coefficients (1-SD Change Impact)")
    axes[1].set_xlabel("Standardized Beta (100k units per 1 SD)")
    for bar, std_val in zip(bars_std, std_vals):
        w = bar.get_width()
        offset = 0.1 if w >= 0 else -0.1
        ha = "left" if w >= 0 else "right"
        axes[1].text(w + offset, bar.get_y() + bar.get_height() / 2, f"{std_val:+.2f}L",
                     va="center", ha=ha, fontsize=8.3, color="#222222")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "05_feature_coefficients.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()

    raw_df, df = load_and_preprocess(DATA_PATH)
    print("=" * 70)
    print("TASK 3: LINEAR REGRESSION - HOUSING PRICE PREDICTION")
    print("=" * 70)
    print(f"Dataset shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print(f"Missing values: {int(raw_df.isnull().sum().sum())}, Duplicate rows: {int(raw_df.duplicated().sum())}")
    print(f"Encoded features: {df.shape[1] - 1} predictors")

    # Separate target and features, using identical train/test indices for both models
    X_all = df.drop(columns=["price"])
    y = df["price"]

    X_train_all, X_test_all, y_train, y_test = train_test_split(
        X_all, y, test_size=0.2, random_state=42
    )
    print(f"Train samples: {len(X_train_all)}, Test samples: {len(X_test_all)}")

    # 1. Simple Linear Regression: price ~ area
    X_train_simple = X_train_all[["area"]]
    X_test_simple = X_test_all[["area"]]

    simple_model = LinearRegression()
    simple_model.fit(X_train_simple, y_train)

    simple_train_pred = simple_model.predict(X_train_simple)
    simple_test_pred = simple_model.predict(X_test_simple)

    simple_train_metrics = compute_metrics(y_train, simple_train_pred, n_features=1)
    simple_test_metrics = compute_metrics(y_test, simple_test_pred, n_features=1)

    print("\n--- Model 1: Simple Linear Regression (price ~ area) ---")
    print(f"Intercept: {simple_model.intercept_:,.2f}")
    print(f"Slope (area): {simple_model.coef_[0]:,.2f} per sq. ft.")
    print(f"Train -> MAE: {simple_train_metrics['MAE']:,.2f} | MSE: {simple_train_metrics['MSE']:,.2f} | "
          f"RMSE: {simple_train_metrics['RMSE']:,.2f} | R2: {simple_train_metrics['R2']:.4f}")
    print(f"Test  -> MAE: {simple_test_metrics['MAE']:,.2f} | MSE: {simple_test_metrics['MSE']:,.2f} | "
          f"RMSE: {simple_test_metrics['RMSE']:,.2f} | R2: {simple_test_metrics['R2']:.4f}")

    # 2. Multiple Linear Regression: price ~ all encoded predictors
    multi_model = LinearRegression()
    multi_model.fit(X_train_all, y_train)

    multi_train_pred = multi_model.predict(X_train_all)
    multi_test_pred = multi_model.predict(X_test_all)

    n_feat = X_train_all.shape[1]
    multi_train_metrics = compute_metrics(y_train, multi_train_pred, n_features=n_feat)
    multi_test_metrics = compute_metrics(y_test, multi_test_pred, n_features=n_feat)

    # 5-fold cross-validation across the full dataset to verify generalization stability
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_r2_simple = cross_val_score(LinearRegression(), X_all[["area"]], y, cv=cv, scoring="r2")
    cv_r2_multi = cross_val_score(LinearRegression(), X_all, y, cv=cv, scoring="r2")

    print("\n--- Model 2: Multiple Linear Regression (all 13 features) ---")
    print(f"Intercept: {multi_model.intercept_:,.2f}")
    print(f"Train -> MAE: {multi_train_metrics['MAE']:,.2f} | MSE: {multi_train_metrics['MSE']:,.2f} | "
          f"RMSE: {multi_train_metrics['RMSE']:,.2f} | R2: {multi_train_metrics['R2']:.4f} | "
          f"Adj R2: {multi_train_metrics['Adj_R2']:.4f}")
    print(f"Test  -> MAE: {multi_test_metrics['MAE']:,.2f} | MSE: {multi_test_metrics['MSE']:,.2f} | "
          f"RMSE: {multi_test_metrics['RMSE']:,.2f} | R2: {multi_test_metrics['R2']:.4f} | "
          f"Adj R2: {multi_test_metrics['Adj_R2']:.4f}")
    print(f"5-Fold CV R2 -> Simple: {cv_r2_simple.mean():.4f} (+/- {cv_r2_simple.std():.4f}) | "
          f"Multiple: {cv_r2_multi.mean():.4f} (+/- {cv_r2_multi.std():.4f})")

    # Standardized coefficients for fair relative comparison
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_all)
    std_model = LinearRegression().fit(X_train_scaled, y_train)

    coef_df = pd.DataFrame({
        "Feature": X_all.columns,
        "Raw_Coef": multi_model.coef_,
        "Std_Beta": std_model.coef_,
    }).sort_values("Std_Beta", key=abs, ascending=False).reset_index(drop=True)

    print("\n--- Feature Coefficients (Sorted by Standardized Impact) ---")
    print(coef_df.round(2).to_string(index=False))

    # Multicollinearity check
    vif_df = compute_vif(X_all)
    print("\n--- Multicollinearity Check (VIF) ---")
    print(vif_df.round(3).to_string(index=False))

    # Generate all charts
    plot_eda_and_correlations(raw_df, df)
    plot_simple_regression(X_train_simple, y_train, X_test_simple, y_test, simple_model, simple_test_metrics)
    plot_actual_vs_predicted(y_test, simple_test_pred, multi_test_pred,
                             simple_test_metrics["R2"], multi_test_metrics["R2"])
    plot_residual_diagnostics(y_test, multi_test_pred)
    plot_coefficients(coef_df)
    print(f"\nSaved 5 plots to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
