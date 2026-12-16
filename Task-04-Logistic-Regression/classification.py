"""
Binary Classification with Logistic Regression on the Breast Cancer Wisconsin dataset.

Covers data loading, stratified train/test splitting, feature standardization,
logistic regression fitting, 5-fold stratified cross-validation, confusion matrix,
precision/recall/F1/ROC-AUC evaluation, sigmoid curve mapping, and threshold tuning.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "breast_cancer.csv"
PLOTS_DIR = BASE_DIR / "plots"

RANDOM_STATE = 42
DEFAULT_THRESHOLD = 0.50
TUNED_THRESHOLD = 0.30


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Compute the logistic sigmoid function 1 / (1 + exp(-z))."""
    return 1.0 / (1.0 + np.exp(-z))


def load_dataset(path: Path) -> pd.DataFrame:
    """Load breast_cancer.csv (target: 1 = Malignant, 0 = Benign)."""
    return pd.read_csv(path)


def evaluate_at_threshold(y_true: pd.Series, y_prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    """Compute classification metrics and confusion-matrix counts at a given probability cutoff."""
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_eda(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Save class distribution and top feature correlations with malignancy."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = df["diagnosis"].value_counts().reindex(["B", "M"])
    labels = ["Benign (0)", "Malignant (1)"]
    colors = ["#4C72B0", "#C44E52"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.52, edgecolor="white")
    total = len(df)
    for bar, count in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + 7,
            f"{count} ({count / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts.values) * 1.16)
    axes[0].set_title("Diagnosis Class Distribution (n = 569)")
    axes[0].set_ylabel("Sample Count")

    corrs = df[feature_cols].corrwith(df["target"]).sort_values(ascending=True)
    top_corrs = corrs.tail(10)
    axes[1].barh(top_corrs.index, top_corrs.values, color="#4C72B0", alpha=0.88)
    for idx, val in enumerate(top_corrs.values):
        axes[1].text(val + 0.012, idx, f"{val:.2f}", va="center", fontsize=8.5)
    axes[1].set_xlim(0, 0.92)
    axes[1].set_title("Top 10 Features Correlated with Malignancy")
    axes[1].set_xlabel("Pearson Correlation with Target (Malignant = 1)")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_class_distribution_and_features.png", bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    y_test: pd.Series,
    y_prob: np.ndarray,
    metrics_default: dict[str, float | int],
    metrics_tuned: dict[str, float | int],
) -> tuple[float, float]:
    """Plot ROC and Precision-Recall curves with operating points for both thresholds."""
    roc_auc = roc_auc_score(y_test, y_prob)
    pr_auc = average_precision_score(y_test, y_prob)

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_test, y_prob)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # ROC Curve
    axes[0].plot(fpr, tpr, color="#2b5c8f", linewidth=2.3, label=f"Logistic Regression (AUC = {roc_auc:.4f})")
    axes[0].plot([0, 1], [0, 1], color="#888888", linestyle="--", linewidth=1.2, label="Random Baseline (AUC = 0.50)")

    def_fpr = 1.0 - metrics_default["specificity"]
    tun_fpr = 1.0 - metrics_tuned["specificity"]
    axes[0].scatter([def_fpr], [metrics_default["recall"]], color="#d62728", s=70, zorder=5,
                    label=f"Threshold = {DEFAULT_THRESHOLD:.2f} (TPR={metrics_default['recall']:.3f}, FPR={def_fpr:.3f})")
    axes[0].scatter([tun_fpr], [metrics_tuned["recall"]], color="#2ca02c", s=70, marker="D", zorder=5,
                    label=f"Threshold = {TUNED_THRESHOLD:.2f} (TPR={metrics_tuned['recall']:.3f}, FPR={tun_fpr:.3f})")

    axes[0].set_title("ROC Curve (Test Set, n = 114)")
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=True)

    # Precision-Recall Curve
    axes[1].plot(rec_curve, prec_curve, color="#2b5c8f", linewidth=2.3, label=f"Logistic Regression (AP = {pr_auc:.4f})")
    baseline_prevalence = float(y_test.mean())
    axes[1].axhline(baseline_prevalence, color="#888888", linestyle="--", linewidth=1.2,
                    label=f"Positive Prevalence ({baseline_prevalence:.2f})")

    axes[1].scatter([metrics_default["recall"]], [metrics_default["precision"]], color="#d62728", s=70, zorder=5,
                    label=f"Threshold = {DEFAULT_THRESHOLD:.2f} (P={metrics_default['precision']:.3f}, R={metrics_default['recall']:.3f})")
    axes[1].scatter([metrics_tuned["recall"]], [metrics_tuned["precision"]], color="#2ca02c", s=70, marker="D", zorder=5,
                    label=f"Threshold = {TUNED_THRESHOLD:.2f} (P={metrics_tuned['precision']:.3f}, R={metrics_tuned['recall']:.3f})")

    axes[1].set_title("Precision-Recall Curve (Test Set, n = 114)")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_ylim(0.30, 1.03)
    axes[1].legend(loc="lower left", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_roc_and_pr_curves.png", bbox_inches="tight")
    plt.close(fig)
    return roc_auc, pr_auc


def plot_sigmoid_curve(y_test: pd.Series, z_scores: np.ndarray, y_prob: np.ndarray) -> None:
    """Plot the logistic sigmoid mapping from linear logit z to probability P(Malignant)."""
    z_min = min(-10.0, float(z_scores.min()) - 1.0)
    z_max = max(10.0, float(z_scores.max()) + 1.0)
    z_grid = np.linspace(z_min, z_max, 500)
    sig_grid = sigmoid(z_grid)

    z_tuned = float(np.log(TUNED_THRESHOLD / (1.0 - TUNED_THRESHOLD)))

    fig, ax = plt.subplots(figsize=(10.5, 5.4))
    ax.plot(z_grid, sig_grid, color="#2b5c8f", linewidth=2.4, label=r"Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$")

    benign_mask = (y_test == 0).values
    malig_mask = (y_test == 1).values

    ax.scatter(
        z_scores[benign_mask],
        y_prob[benign_mask],
        color="#4C72B0",
        alpha=0.80,
        edgecolor="white",
        linewidth=0.6,
        s=52,
        label="Actual Benign (y = 0)",
        zorder=4,
    )
    ax.scatter(
        z_scores[malig_mask],
        y_prob[malig_mask],
        color="#C44E52",
        alpha=0.85,
        edgecolor="white",
        linewidth=0.6,
        s=52,
        marker="^",
        label="Actual Malignant (y = 1)",
        zorder=4,
    )

    ax.axhline(DEFAULT_THRESHOLD, color="#d62728", linestyle="--", linewidth=1.3,
               label=f"Default cutoff p = {DEFAULT_THRESHOLD:.2f} (z = 0.00)")
    ax.axvline(0.0, color="#d62728", linestyle=":", linewidth=1.1, alpha=0.7)

    ax.axhline(TUNED_THRESHOLD, color="#2ca02c", linestyle="-.", linewidth=1.4,
               label=f"Tuned cutoff p = {TUNED_THRESHOLD:.2f} (z = {z_tuned:.2f})")
    ax.axvline(z_tuned, color="#2ca02c", linestyle=":", linewidth=1.1, alpha=0.7)

    ax.set_xlim(-12, 12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title("Sigmoid Mapping from Linear Logit (z = w·x + b) to Predicted Malignancy Probability")
    ax.set_xlabel("Linear Logit Score (z)")
    ax.set_ylabel("Predicted Probability P(Malignant)")
    ax.legend(loc="center right", fontsize=8.5, frameon=True)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_sigmoid_curve_and_logits.png", bbox_inches="tight")
    plt.close(fig)


def plot_threshold_and_confusion_matrices(
    y_test: pd.Series,
    y_prob: np.ndarray,
    sweep_df: pd.DataFrame,
    metrics_default: dict[str, float | int],
    metrics_tuned: dict[str, float | int],
) -> None:
    """Plot precision/recall/F1 across thresholds alongside confusion matrices at 0.50 and 0.30."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    axes[0].plot(sweep_df["threshold"], sweep_df["precision"], color="#4C72B0", linewidth=2.1, label="Precision")
    axes[0].plot(sweep_df["threshold"], sweep_df["recall"], color="#C44E52", linewidth=2.1, label="Recall")
    axes[0].plot(sweep_df["threshold"], sweep_df["f1"], color="#2ca02c", linewidth=2.1, linestyle="--", label="F1-Score")
    axes[0].axvline(DEFAULT_THRESHOLD, color="#d62728", linestyle=":", linewidth=1.4, label=f"Default ({DEFAULT_THRESHOLD:.2f})")
    axes[0].axvline(TUNED_THRESHOLD, color="#2ca02c", linestyle="-.", linewidth=1.5, label=f"Tuned ({TUNED_THRESHOLD:.2f})")
    axes[0].set_title("Precision, Recall & F1 vs. Threshold")
    axes[0].set_xlabel("Decision Threshold")
    axes[0].set_ylabel("Score")
    axes[0].set_ylim(0.65, 1.02)
    axes[0].legend(loc="lower left", fontsize=8.2, frameon=True)

    for ax, m, title_prefix in [
        (axes[1], metrics_default, f"Default Threshold = {DEFAULT_THRESHOLD:.2f}"),
        (axes[2], metrics_tuned, f"Tuned Threshold = {TUNED_THRESHOLD:.2f}"),
    ]:
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=1.0,
            linecolor="white",
            annot_kws={"size": 13, "weight": "bold"},
            xticklabels=["Pred Benign", "Pred Malignant"],
            yticklabels=["Actual Benign", "Actual Malignant"],
            ax=ax,
        )
        ax.set_title(f"{title_prefix}\nP={m['precision']:.3f}, R={m['recall']:.3f}, FN={m['fn']}")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_threshold_tuning_and_cm.png", bbox_inches="tight")
    plt.close(fig)


def plot_top_coefficients(model: LogisticRegression, feature_names: list[str], top_n: int = 12) -> pd.DataFrame:
    """Plot the largest-magnitude standardized logistic regression coefficients (log-odds)."""
    coef_df = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": model.coef_[0],
    })
    coef_df["Abs_Coefficient"] = coef_df["Coefficient"].abs()
    top_df = coef_df.sort_values("Abs_Coefficient", ascending=False).head(top_n).sort_values("Coefficient")

    colors = ["#C44E52" if val > 0 else "#4C72B0" for val in top_df["Coefficient"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.barh(top_df["Feature"], top_df["Coefficient"], color=colors, alpha=0.9)
    ax.axvline(0.0, color="#333333", linewidth=1.0)

    for idx, val in enumerate(top_df["Coefficient"]):
        offset = 0.04 if val >= 0 else -0.04
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.5)

    x_pad = max(top_df["Abs_Coefficient"]) * 0.22
    ax.set_xlim(top_df["Coefficient"].min() - x_pad, top_df["Coefficient"].max() + x_pad)
    ax.set_title(f"Top {top_n} Standardized Logistic Regression Coefficients (Log-Odds)")
    ax.set_xlabel("Coefficient Weight (+ increases P(Malignant), - decreases P(Malignant))")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_feature_coefficients.png", bbox_inches="tight")
    plt.close(fig)
    return coef_df.sort_values("Abs_Coefficient", ascending=False).reset_index(drop=True)


def main() -> None:
    setup_plot_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    feature_cols = [c for c in df.columns if c not in ("target", "diagnosis")]
    X = df[feature_cols]
    y = df["target"]

    print(f"Dataset shape: {df.shape[0]} rows, {len(feature_cols)} features")
    print(f"Missing values: {int(df.isna().sum().sum())}, Duplicate rows: {int(df.duplicated().sum())}")
    print(f"Class balance -> Benign (0): {int((y == 0).sum())} ({(y == 0).mean():.1%}), "
          f"Malignant (1): {int((y == 1).sum())} ({(y == 1).mean():.1%})")

    plot_eda(df, feature_cols)

    # Stratified 80/20 split preserves the Benign/Malignant ratio in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"\nTrain/Test split: {len(X_train)} train / {len(X_test)} test "
          f"(test positives: {int(y_test.sum())}/{len(y_test)})")

    # Fit StandardScaler strictly on X_train to avoid test-set leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(X_train_scaled, y_train)

    # Verify sigmoid(z) matches predict_proba[:, 1]
    z_test = clf.decision_function(X_test_scaled)
    y_prob = clf.predict_proba(X_test_scaled)[:, 1]
    max_sig_diff = float(np.max(np.abs(sigmoid(z_test) - y_prob)))
    print(f"Sigmoid check -> max |sigmoid(z) - predict_proba| = {max_sig_diff:.2e}")

    # 5-fold stratified CV with scaling inside each fold
    cv_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_results = cross_validate(
        cv_pipe,
        X,
        y,
        cv=cv,
        scoring=["accuracy", "precision", "recall", "f1", "roc_auc"],
    )
    print("\n5-Fold Stratified CV (mean +/- std):")
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        vals = cv_results[f"test_{metric}"]
        print(f"  {metric:10s}: {vals.mean():.4f} +/- {vals.std():.4f}")

    # Threshold sweep across fine grid for plotting + discrete table
    fine_thresholds = np.linspace(0.05, 0.95, 181)
    sweep_df = pd.DataFrame([evaluate_at_threshold(y_test, y_prob, float(t)) for t in fine_thresholds])

    print("\nThreshold sweep summary (Test Set, n = 114):")
    table_thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    table_df = pd.DataFrame([evaluate_at_threshold(y_test, y_prob, t) for t in table_thresholds])
    print(table_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    metrics_default = evaluate_at_threshold(y_test, y_prob, DEFAULT_THRESHOLD)
    metrics_tuned = evaluate_at_threshold(y_test, y_prob, TUNED_THRESHOLD)

    roc_auc, pr_auc = plot_roc_and_pr_curves(y_test, y_prob, metrics_default, metrics_tuned)
    plot_sigmoid_curve(y_test, z_test, y_prob)
    plot_threshold_and_confusion_matrices(y_test, y_prob, sweep_df, metrics_default, metrics_tuned)
    coef_df = plot_top_coefficients(clf, feature_cols, top_n=12)

    print(f"\nTest ROC-AUC: {roc_auc:.4f} | Test PR-AUC (Average Precision): {pr_auc:.4f}")
    print("\nClassification Report at Default Threshold (0.50):")
    print(classification_report(y_test, (y_prob >= DEFAULT_THRESHOLD).astype(int),
                                target_names=["Benign (0)", "Malignant (1)"], digits=4))

    print(f"Classification Report at Tuned Threshold ({TUNED_THRESHOLD:.2f}):")
    print(classification_report(y_test, (y_prob >= TUNED_THRESHOLD).astype(int),
                                target_names=["Benign (0)", "Malignant (1)"], digits=4))

    print("Top 10 Features by |Standardized Coefficient|:")
    print(coef_df[["Feature", "Coefficient"]].head(10).to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print(f"\nSaved 5 plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
