"""
Exploratory Data Analysis (EDA) on the Titanic dataset.

Generates summary statistics, static charts (Matplotlib & Seaborn),
and interactive HTML plots (Plotly) into the plots/ directory.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
PLOTS_DIR = BASE_DIR / "plots"

# Consistent palette: muted blue for did not survive (0), teal/orange or warm coral for survived (1)
SURVIVAL_PALETTE = {0: "#4C72B0", 1: "#DD8452"}


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 140
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def print_summary_statistics(df: pd.DataFrame) -> None:
    print("=" * 65)
    print("TITANIC DATASET - EXPLORATORY DATA ANALYSIS SUMMARY")
    print("=" * 65)
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Duplicate rows: {df.duplicated().sum()}")

    print("\n--- Missing Values ---")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    for col, count in missing.items():
        pct = count / len(df) * 100
        print(f"  {col:<10}: {count:>3} ({pct:.2f}%)")

    num_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    stats = df[num_cols].describe().T
    stats["median"] = df[num_cols].median()
    stats["skew"] = df[num_cols].skew()
    cols_order = ["count", "mean", "median", "std", "min", "25%", "50%", "75%", "max", "skew"]
    print("\n--- Numeric Summary Statistics ---")
    print(stats[cols_order].round(3).to_string())

    print("\n--- IQR Outlier Check (Raw Data) ---")
    for col in ["Age", "Fare", "SibSp", "Parch"]:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = ((s < lower) | (s > upper)).sum()
        print(
            f"  {col:<6}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
            f"Bounds=[{lower:.2f}, {upper:.2f}], Flagged={outliers} ({outliers / len(s) * 100:.1f}%)"
        )

    print("\n--- Survival Breakdown ---")
    print(f"  Overall survival rate: {df['Survived'].mean() * 100:.2f}%")
    for col in ["Sex", "Pclass", "Embarked"]:
        grp = df.groupby(col)["Survived"].agg(["count", "mean"])
        grp["mean"] = (grp["mean"] * 100).round(2)
        print(f"\nBy {col}:")
        print(grp.rename(columns={"mean": "survival_%"}).to_string())

    print("\n--- Notable Data Quirks ---")
    print(f"  Zero-fare passengers: {(df['Fare'] == 0).sum()}")
    print(f"  Passengers with Fare > 200: {(df['Fare'] > 200).sum()}")
    print(f"  Shared tickets (count > 1): {(df['Ticket'].value_counts() > 1).sum()}")


def plot_missing_and_target(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Left: Missing values
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=True)
    pcts = (missing / len(df)) * 100
    bars = axes[0].barh(missing.index, missing.values, color=["#6baed6", "#3182bd", "#08519c"])
    axes[0].set_title("Missing Values by Column")
    axes[0].set_xlabel("Missing Row Count")
    axes[0].set_xlim(0, missing.max() * 1.25)
    for bar, pct in zip(bars, pcts):
        w = bar.get_width()
        axes[0].text(w + 12, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({pct:.1f}%)", va="center", fontsize=9)

    # Right: Survival distribution
    counts = df["Survived"].value_counts().sort_index()
    labels = ["Did Not Survive (0)", "Survived (1)"]
    colors = [SURVIVAL_PALETTE[0], SURVIVAL_PALETTE[1]]
    bars2 = axes[1].bar(labels, counts.values, color=colors, width=0.55)
    axes[1].set_title("Target Distribution (Survived)")
    axes[1].set_ylabel("Passenger Count")
    axes[1].set_ylim(0, counts.max() * 1.18)
    for bar in bars2:
        h = bar.get_height()
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 12,
            f"{int(h)} ({h / len(df) * 100:.1f}%)",
            ha="center",
            fontsize=9,
        )

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "01_missing_and_target.png", bbox_inches="tight")
    plt.close(fig)


def plot_numeric_histograms(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    axes = axes.ravel()

    # Continuous features with KDE + mean/median lines
    for ax, col in zip(axes[:2], ["Age", "Fare"]):
        series = df[col].dropna()
        sns.histplot(series, bins=30, kde=True, ax=ax, color="#4C72B0", alpha=0.7)
        mean_val = series.mean()
        med_val = series.median()
        ax.axvline(mean_val, color="#d62728", linestyle="--", linewidth=1.6, label=f"Mean: {mean_val:.2f}")
        ax.axvline(med_val, color="#2ca02c", linestyle="-.", linewidth=1.6, label=f"Median: {med_val:.2f}")
        ax.set_title(f"{col} Distribution (skew = {series.skew():.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.legend(frameon=True)

    # Discrete count features
    for ax, col in zip(axes[2:], ["SibSp", "Parch"]):
        series = df[col].dropna()
        sns.histplot(series, discrete=True, ax=ax, color="#55A868", alpha=0.8)
        ax.set_title(f"{col} Distribution (skew = {series.skew():.2f})")
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
        ax.set_xticks(sorted(series.unique()))

    plt.suptitle("Histograms of Numeric Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "02_numeric_histograms.png", bbox_inches="tight")
    plt.close(fig)


def plot_numeric_boxplots(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    cols = ["Age", "Fare", "SibSp", "Parch"]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#8172B3"]

    for ax, col, color in zip(axes.ravel(), cols, colors):
        series = df[col].dropna()
        sns.boxplot(x=series, ax=ax, color=color, fliersize=4, width=0.45)
        q1, med, q3 = series.quantile([0.25, 0.5, 0.75])
        ax.set_title(f"{col} Boxplot (Median={med:.2f}, IQR={q3 - q1:.2f})")
        ax.set_xlabel(col)

    plt.suptitle("Boxplots & Spread of Numeric Features", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "03_numeric_boxplots.png", bbox_inches="tight")
    plt.close(fig)


def plot_correlation_heatmaps(df: pd.DataFrame) -> None:
    # Exclude PassengerId because it is an arbitrary row index
    corr_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    pearson = df[corr_cols].corr(method="pearson")
    spearman = df[corr_cols].corr(method="spearman")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    mask = np.triu(np.ones_like(pearson, dtype=bool), k=1)

    sns.heatmap(
        pearson,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        ax=axes[0],
        cbar_kws={"shrink": 0.8},
    )
    axes[0].set_title("Pearson Correlation (Linear)")

    sns.heatmap(
        spearman,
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
    axes[1].set_title("Spearman Correlation (Rank / Monotonic)")

    plt.suptitle("Feature Correlation Matrices (Numeric Columns)", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "04_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)


def plot_pairplot(df: pd.DataFrame) -> None:
    pair_cols = ["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]
    plot_df = df[pair_cols].dropna().copy()
    plot_df["Survived"] = plot_df["Survived"].map({0: "No", 1: "Yes"})

    g = sns.pairplot(
        plot_df,
        hue="Survived",
        palette={"No": SURVIVAL_PALETTE[0], "Yes": SURVIVAL_PALETTE[1]},
        corner=True,
        diag_kind="kde",
        plot_kws={"alpha": 0.55, "s": 24, "edgecolor": "none"},
    )
    g.figure.suptitle("Pairplot of Numeric Features by Survival", fontsize=14, fontweight="bold", y=1.01)
    g.savefig(PLOTS_DIR / "05_pairplot.png", bbox_inches="tight")
    plt.close(g.figure)


def plot_categorical_and_subgroup_survival(df: pd.DataFrame) -> None:
    work = df.copy()
    work["FamilySize"] = work["SibSp"] + work["Parch"] + 1

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Survival rate by Sex and Pclass
    piv = work.pivot_table(index="Pclass", columns="Sex", values="Survived", aggfunc="mean") * 100
    piv.plot(kind="bar", ax=axes[0, 0], color=["#e377c2", "#4C72B0"], rot=0, width=0.65)
    axes[0, 0].set_title("Survival Rate by Passenger Class and Sex")
    axes[0, 0].set_ylabel("Survival Rate (%)")
    axes[0, 0].set_xlabel("Passenger Class (1 = Highest)")
    axes[0, 0].set_ylim(0, 110)
    for container in axes[0, 0].containers:
        axes[0, 0].bar_label(container, fmt="%.1f%%", padding=2, fontsize=8.5)

    # 2. Fare distribution by Pclass and Survival (log scale helps show wide range)
    sns.boxplot(
        data=work,
        x="Pclass",
        y="Fare",
        hue="Survived",
        palette=SURVIVAL_PALETTE,
        ax=axes[0, 1],
        fliersize=3,
    )
    axes[0, 1].set_yscale("symlog", linthresh=5)
    axes[0, 1].set_ylim(-0.1, 700)
    axes[0, 1].set_title("Fare by Pclass and Survival (symlog scale)")
    axes[0, 1].set_xlabel("Passenger Class")
    axes[0, 1].set_ylabel("Fare (symlog)")
    handles, _ = axes[0, 1].get_legend_handles_labels()
    axes[0, 1].legend(handles, ["Did Not Survive", "Survived"], title="Outcome", frameon=True)

    # 3. Age distribution by Survival
    work["Outcome"] = work["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    sns.kdeplot(
        data=work,
        x="Age",
        hue="Outcome",
        fill=True,
        common_norm=False,
        clip=(0, None),
        palette={"Did Not Survive": SURVIVAL_PALETTE[0], "Survived": SURVIVAL_PALETTE[1]},
        alpha=0.45,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("Age Density by Survival Outcome")
    axes[1, 0].set_xlabel("Age (Years)")
    axes[1, 0].set_ylabel("Density")

    # 4. Survival rate by FamilySize
    fam = work.groupby("FamilySize")["Survived"].agg(["count", "mean"]).reset_index()
    fam["pct"] = fam["mean"] * 100
    bars = axes[1, 1].bar(fam["FamilySize"].astype(str), fam["pct"], color="#55A868", width=0.65)
    axes[1, 1].set_title("Survival Rate by Family Size (SibSp + Parch + 1)")
    axes[1, 1].set_xlabel("Family Size")
    axes[1, 1].set_ylabel("Survival Rate (%)")
    axes[1, 1].set_ylim(0, 90)
    for bar, cnt in zip(bars, fam["count"]):
        h = bar.get_height()
        axes[1, 1].text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{h:.0f}%\n(n={cnt})",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    plt.suptitle("Key Patterns & Subgroup Survival Analysis", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "06_subgroup_patterns.png", bbox_inches="tight")
    plt.close(fig)


def save_interactive_plotly_charts(df: pd.DataFrame) -> None:
    plot_df = df.copy()
    plot_df["Outcome"] = plot_df["Survived"].map({0: "Did Not Survive", 1: "Survived"})
    plot_df["Class"] = plot_df["Pclass"].map({1: "1st Class", 2: "2nd Class", 3: "3rd Class"})

    fig_scatter = px.scatter(
        plot_df.dropna(subset=["Age"]),
        x="Age",
        y="Fare",
        color="Outcome",
        facet_col="Class",
        hover_data=["Name", "Sex", "SibSp", "Parch", "Ticket", "Embarked"],
        marginal_y="box",
        color_discrete_map={"Did Not Survive": "#4C72B0", "Survived": "#DD8452"},
        title="Interactive Titanic EDA: Age vs Fare by Passenger Class & Survival",
        opacity=0.72,
    )
    fig_scatter.update_layout(template="plotly_white", height=520)
    fig_scatter.write_html(PLOTS_DIR / "interactive_age_fare.html", include_plotlyjs="cdn")

    sunburst_df = plot_df.groupby(["Class", "Sex", "Outcome"]).size().reset_index(name="Passengers")
    fig_sunburst = px.sunburst(
        sunburst_df,
        path=["Class", "Sex", "Outcome"],
        values="Passengers",
        color="Outcome",
        color_discrete_map={"Did Not Survive": "#4C72B0", "Survived": "#DD8452", "(?)": "#EAEAEA"},
        title="Interactive Breakdown: Passenger Class -> Sex -> Survival",
    )
    fig_sunburst.update_traces(textinfo="label+percent parent")
    fig_sunburst.update_layout(template="plotly_white", height=540)
    fig_sunburst.write_html(PLOTS_DIR / "interactive_survival_sunburst.html", include_plotlyjs="cdn")


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    setup_plot_style()
    df = pd.read_csv(DATA_PATH)

    print_summary_statistics(df)
    plot_missing_and_target(df)
    plot_numeric_histograms(df)
    plot_numeric_boxplots(df)
    plot_correlation_heatmaps(df)
    plot_pairplot(df)
    plot_categorical_and_subgroup_survival(df)
    save_interactive_plotly_charts(df)

    print(f"\nSaved all charts to: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
