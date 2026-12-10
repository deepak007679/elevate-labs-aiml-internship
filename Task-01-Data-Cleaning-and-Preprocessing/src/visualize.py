"""Publication-quality visualizations for Elevate Labs Task 1."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.preprocess import detect_outliers_iqr


sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
PALETTE = {"primary": "#2563EB", "secondary": "#F59E0B", "danger": "#DC2626", "success": "#059669"}


def plot_missing_values(raw_df: pd.DataFrame, out_path: Path) -> None:
    """Plot missing value counts/percentages and missingness heatmap."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.3]})

    missing = raw_df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    pct = (missing / len(raw_df) * 100).round(2)

    bars = axes[0].barh(missing.index, missing.values, color=["#3B82F6", "#F59E0B", "#EF4444"][: len(missing)])
    axes[0].set_title("Missing Values per Column", fontweight="bold", pad=12)
    axes[0].set_xlabel("Number of Missing Rows (out of 891)")
    axes[0].set_xlim(0, max(missing.values) * 1.28)
    for bar, count, p in zip(bars, missing.values, pct.values):
        axes[0].text(
            count + 12,
            bar.get_y() + bar.get_height() / 2,
            f"{count} ({p:.1f}%)",
            va="center",
            fontsize=10,
            fontweight="semibold",
        )

    sns.heatmap(
        raw_df.isnull().T,
        cbar=False,
        cmap=["#E2E8F0", "#EF4444"],
        yticklabels=raw_df.columns,
        xticklabels=False,
        ax=axes[1],
    )
    axes[1].set_title("Missingness Pattern Across All 891 Passengers (Red = Null)", fontweight="bold", pad=12)
    axes[1].set_xlabel("Passenger Index (0 to 890)")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_eda_overview(raw_df: pd.DataFrame, out_path: Path) -> None:
    """Plot target distribution and key exploratory survival patterns."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Target class balance
    counts = raw_df["Survived"].value_counts().sort_index()
    labels = ["Did Not Survive (0)", "Survived (1)"]
    bars = axes[0, 0].bar(labels, counts.values, color=["#64748B", "#10B981"], width=0.55)
    axes[0, 0].set_title("Target Variable Class Balance (Survived)", fontweight="bold")
    axes[0, 0].set_ylabel("Passenger Count")
    axes[0, 0].set_ylim(0, max(counts.values) * 1.18)
    for bar, c in zip(bars, counts.values):
        axes[0, 0].text(
            bar.get_x() + bar.get_width() / 2,
            c + 12,
            f"{c} ({c / len(raw_df) * 100:.1f}%)",
            ha="center",
            fontweight="semibold",
        )

    # 2. Survival by Sex
    sns.barplot(data=raw_df, x="Sex", y="Survived", hue="Sex", palette=["#3B82F6", "#EC4899"], legend=False, ax=axes[0, 1], errorbar=None)
    axes[0, 1].set_title("Survival Rate by Gender", fontweight="bold")
    axes[0, 1].set_ylabel("Survival Rate")
    axes[0, 1].set_ylim(0, 1.0)
    for p in axes[0, 1].patches:
        axes[0, 1].text(p.get_x() + p.get_width() / 2, p.get_height() + 0.03, f"{p.get_height()*100:.1f}%", ha="center", fontweight="semibold")

    # 3. Survival by Pclass
    sns.barplot(
        data=raw_df,
        x="Pclass",
        y="Survived",
        hue="Pclass",
        palette=["#1E3A8A", "#3B82F6", "#60A5FA"],
        legend=False,
        ax=axes[1, 0],
        errorbar=None,
    )
    axes[1, 0].set_title("Survival Rate by Passenger Class (Pclass)", fontweight="bold")
    axes[1, 0].set_xlabel("Ticket Class (1 = 1st, 3 = 3rd)")
    axes[1, 0].set_ylabel("Survival Rate")
    axes[1, 0].set_ylim(0, 1.0)
    for p in axes[1, 0].patches:
        axes[1, 0].text(p.get_x() + p.get_width() / 2, p.get_height() + 0.03, f"{p.get_height()*100:.1f}%", ha="center", fontweight="semibold")

    # 4. Age Distribution by Survival
    sns.histplot(data=raw_df, x="Age", hue="Survived", kde=True, bins=25, palette={0: "#64748B", 1: "#10B981"}, ax=axes[1, 1], alpha=0.55)
    axes[1, 1].set_title("Age Distribution by Survival Outcome", fontweight="bold")
    axes[1, 1].set_xlabel("Age (Years)")
    axes[1, 1].legend(title="Survived", labels=["1 (Yes)", "0 (No)"])

    plt.suptitle("Titanic Dataset — Exploratory Data Analysis (Raw Data)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_outliers_before_after(
    before_df: pd.DataFrame,
    after_df: pd.DataFrame,
    columns: list[str],
    out_path: Path,
) -> None:
    """Plot boxplots of numerical features before and after IQR outlier removal."""
    report_df, _ = detect_outliers_iqr(before_df, columns=columns)
    fig, axes = plt.subplots(2, len(columns), figsize=(13, 7.5))

    for idx, col in enumerate(columns):
        row_info = report_df.loc[report_df["feature"] == col].iloc[0]

        sns.boxplot(x=before_df[col], ax=axes[0, idx], color="#F87171", flierprops={"marker": "o", "markersize": 4, "alpha": 0.6})
        axes[0, idx].axvline(row_info["upper_bound"], color="#991B1B", linestyle="--", linewidth=1.3, label=f"Upper IQR: {row_info['upper_bound']:.1f}")
        if row_info["lower_bound"] > before_df[col].min():
            axes[0, idx].axvline(row_info["lower_bound"], color="#991B1B", linestyle="--", linewidth=1.3, label=f"Lower IQR: {row_info['lower_bound']:.1f}")
        axes[0, idx].set_title(
            f"{col} — BEFORE Outlier Removal\n({int(row_info['outlier_count'])} outliers / {row_info['outlier_percent']}% | n={len(before_df)})",
            fontweight="bold",
        )
        axes[0, idx].legend(loc="upper right", fontsize=9)

        sns.boxplot(x=after_df[col], ax=axes[1, idx], color="#34D399", flierprops={"marker": "o", "markersize": 4, "alpha": 0.6})
        axes[1, idx].set_title(
            f"{col} — AFTER IQR Outlier Removal\n(Clean range: [{after_df[col].min():.1f}, {after_df[col].max():.1f}] | n={len(after_df)})",
            fontweight="bold",
        )

    plt.suptitle("Outlier Detection & Removal Using IQR Method (1.5 × IQR)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_scaling_comparison(
    raw_clean_df: pd.DataFrame,
    std_df: pd.DataFrame,
    minmax_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Compare Raw vs Standardized (Z-score) vs Normalized (Min-Max) distributions."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.5))
    cols = ["Age", "Fare"]
    variants = [
        ("Raw (Imputed)", raw_clean_df, "#64748B"),
        ("StandardScaler (μ=0, σ=1)", std_df, "#2563EB"),
        ("MinMaxScaler ([0, 1])", minmax_df, "#059669"),
    ]

    for r, col in enumerate(cols):
        for c, (label, df_var, color) in enumerate(variants):
            sns.histplot(df_var[col], kde=True, bins=25, color=color, ax=axes[r, c], alpha=0.7)
            mean_val = float(df_var[col].mean())
            mean_val = 0.0 if abs(mean_val) < 1e-9 else mean_val
            std_val = float(df_var[col].std())
            axes[r, c].set_title(f"{col} — {label}\nmean={mean_val:.2f}, std={std_val:.2f}", fontweight="bold", fontsize=10.5)
            axes[r, c].set_xlabel(col)

    plt.suptitle("Feature Scaling Comparison: Raw vs Standardization vs Normalization", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_correlation_and_model_impact(
    encoded_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot top correlations with Survived and 5-fold CV impact of preprocessing."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1, 1.15]})

    corr = encoded_df.corr(numeric_only=True)["Survived"].drop("Survived").sort_values()
    colors = ["#EF4444" if v < 0 else "#10B981" for v in corr.values]
    axes[0].barh(corr.index, corr.values, color=colors)
    axes[0].axvline(0, color="#334155", linewidth=1)
    axes[0].set_title("Feature Correlation with Survival (Post-Encoding)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Pearson Correlation Coefficient")

    short_labels = {
        "1. Minimal Raw (Numeric Only)": "1. Raw Numeric\n(No Encoding/Scale)",
        "2. Cleaned + Encoded (Unscaled)": "2. Cleaned +\nEncoded",
        "3. Full Pipeline (+ StandardScaler)": "3. Full Pipeline\n(+ Scaling)",
        "4. Full Pipeline (+ IQR Outlier Removal)": "4. Full Pipeline\n(+ IQR Removal)",
    }
    plot_df = benchmark_df.copy()
    plot_df["stage_short"] = plot_df["stage"].map(short_labels)

    sns.barplot(
        data=plot_df,
        x="stage_short",
        y="roc_auc_mean",
        hue="model",
        palette={"LogisticRegression": "#2563EB", "KNN (k=7)": "#10B981", "RandomForest": "#F59E0B"},
        ax=axes[1],
    )
    axes[1].set_title("5-Fold Stratified CV ROC-AUC (%) Across Preprocessing Stages", fontweight="bold", pad=10)
    axes[1].set_xlabel("Preprocessing Pipeline Stage")
    axes[1].set_ylabel("ROC-AUC (%)")
    axes[1].set_ylim(60, 92)
    axes[1].legend(title="Model", loc="lower right")
    for p in axes[1].patches:
        h = p.get_height()
        if h > 0:
            axes[1].text(p.get_x() + p.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
