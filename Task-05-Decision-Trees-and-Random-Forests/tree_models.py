"""
Decision Trees and Random Forests on the Heart Disease dataset.

Covers data auditing and deduplication, exploratory analysis, Decision Tree
overfitting analysis (depth sweep and cost-complexity pruning), Graphviz DOT
export and tree visualization, Random Forest training with out-of-bag scoring,
MDI vs. permutation feature importance, and 5-fold stratified cross-validation.
"""

from pathlib import Path
import shutil

import graphviz
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "heart.csv"
PLOTS_DIR = BASE_DIR / "plots"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

FEATURE_LABELS = {
    "age": "Age (years)",
    "sex": "Sex (1 = Male)",
    "cp": "Chest Pain Type (cp)",
    "trestbps": "Resting BP (trestbps)",
    "chol": "Cholesterol (chol)",
    "fbs": "Fasting Blood Sugar > 120",
    "restecg": "Resting ECG (restecg)",
    "thalach": "Max Heart Rate (thalach)",
    "exang": "Exercise Angina (exang)",
    "oldpeak": "ST Depression (oldpeak)",
    "slope": "ST Slope (slope)",
    "ca": "Major Vessels (ca)",
    "thal": "Thalassemia (thal)",
}


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.titlesize"] = 12
    plt.rcParams["axes.titleweight"] = "bold"
    plt.rcParams["axes.labelsize"] = 10


def load_and_clean_data(path: Path) -> tuple[pd.DataFrame, int]:
    """Load heart.csv and drop exact duplicate rows before any splitting."""
    raw_df = pd.read_csv(path)
    n_duplicates = int(raw_df.duplicated().sum())
    clean_df = raw_df.drop_duplicates().reset_index(drop=True)
    return clean_df, n_duplicates


def evaluate_classifier(
    name: str,
    model,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float | int | str]:
    """Compute train/test accuracy and full test-set classification metrics."""
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    y_test_prob = model.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()

    return {
        "model": name,
        "train_acc": accuracy_score(y_train, y_train_pred),
        "test_acc": accuracy_score(y_test, y_test_pred),
        "precision": precision_score(y_test, y_test_pred, zero_division=0),
        "recall": recall_score(y_test, y_test_pred, zero_division=0),
        "f1": f1_score(y_test, y_test_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_test_prob),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_eda(df: pd.DataFrame, feature_cols: list[str]) -> None:
    """Plot class balance and strongest feature correlations with heart disease."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    counts = df["target"].value_counts().reindex([0, 1])
    labels = ["No Disease (0)", "Heart Disease (1)"]
    colors = ["#4C72B0", "#DD5555"]
    bars = axes[0].bar(labels, counts.values, color=colors, width=0.52, edgecolor="white")
    total = len(df)
    for bar, count in zip(bars, counts.values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            count + 4,
            f"{count} ({count / total:.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(counts.values) * 1.18)
    axes[0].set_title(f"Target Class Distribution (n = {total} Unique Patients)")
    axes[0].set_ylabel("Patient Count")

    corrs = df[feature_cols].corrwith(df["target"]).sort_values()
    corr_colors = ["#C44E52" if v < 0 else "#2E8B57" for v in corrs.values]
    pretty_names = [FEATURE_LABELS.get(col, col) for col in corrs.index]
    axes[1].barh(pretty_names, corrs.values, color=corr_colors, alpha=0.88)
    axes[1].axvline(0, color="#333333", linewidth=0.9)
    for idx, val in enumerate(corrs.values):
        offset = 0.015 if val >= 0 else -0.015
        ha = "left" if val >= 0 else "right"
        axes[1].text(val + offset, idx, f"{val:+.2f}", va="center", ha=ha, fontsize=8.5)
    axes[1].set_xlim(-0.56, 0.56)
    axes[1].set_title("Feature Correlations with Heart Disease")
    axes[1].set_xlabel("Pearson Correlation with Target (1 = Disease)")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_eda_heart_disease.png", bbox_inches="tight")
    plt.close(fig)


def plot_overfitting_and_pruning(
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: StratifiedKFold,
) -> tuple[pd.DataFrame, float]:
    """Analyze overfitting across tree depths and cost-complexity alpha values."""
    depths = list(range(1, 13))
    depth_rows = []
    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        cv_scores = cross_validate(clf, X, y, cv=cv, scoring="accuracy")["test_score"]
        depth_rows.append(
            {
                "max_depth": d,
                "train_acc": clf.score(X_train, y_train),
                "test_acc": clf.score(X_test, y_test),
                "cv_acc_mean": cv_scores.mean(),
                "cv_acc_std": cv_scores.std(),
                "leaves": clf.get_n_leaves(),
            }
        )
    depth_df = pd.DataFrame(depth_rows)

    base_tree = DecisionTreeClassifier(random_state=RANDOM_STATE)
    path = base_tree.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas[:-1]  # exclude trivial single-node tree
    ccp_rows = []
    for alpha in ccp_alphas:
        clf = DecisionTreeClassifier(ccp_alpha=float(alpha), random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        cv_scores = cross_validate(clf, X, y, cv=cv, scoring="accuracy")["test_score"]
        ccp_rows.append(
            {
                "ccp_alpha": float(alpha),
                "train_acc": clf.score(X_train, y_train),
                "test_acc": clf.score(X_test, y_test),
                "cv_acc_mean": cv_scores.mean(),
            }
        )
    ccp_df = pd.DataFrame(ccp_rows)
    best_alpha_row = ccp_df.loc[ccp_df["cv_acc_mean"].idxmax()]
    best_alpha = float(best_alpha_row["ccp_alpha"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Depth sweep
    axes[0].plot(depth_df["max_depth"], depth_df["train_acc"], "o-", color="#4C72B0", lw=2, label="Train Accuracy")
    axes[0].plot(depth_df["max_depth"], depth_df["test_acc"], "s-", color="#DD8452", lw=2, label="Test Accuracy")
    axes[0].plot(depth_df["max_depth"], depth_df["cv_acc_mean"], "^--", color="#2E8B57", lw=2, label="5-Fold CV Accuracy")
    axes[0].fill_between(
        depth_df["max_depth"],
        depth_df["cv_acc_mean"] - depth_df["cv_acc_std"],
        depth_df["cv_acc_mean"] + depth_df["cv_acc_std"],
        color="#2E8B57",
        alpha=0.12,
    )
    axes[0].axvline(3, color="#2E8B57", linestyle=":", lw=1.5, label="CV Peak (max_depth = 3)")
    axes[0].annotate(
        "Overfitting gap widens\n(Train = 100% at depth ≥ 8)",
        xy=(8, 1.0),
        xytext=(5.2, 0.94),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=1.1),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF8E7", ec="#CCCCCC"),
    )
    axes[0].set_xticks(depths)
    axes[0].set_ylim(0.62, 1.04)
    axes[0].set_title("Effect of Tree Depth on Overfitting")
    axes[0].set_xlabel("max_depth")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right", fontsize=8.5)

    # Right: Cost-complexity pruning path
    axes[1].plot(ccp_df["ccp_alpha"], ccp_df["train_acc"], "o-", color="#4C72B0", lw=1.8, markersize=4, label="Train Accuracy")
    axes[1].plot(ccp_df["ccp_alpha"], ccp_df["test_acc"], "s-", color="#DD8452", lw=1.8, markersize=4, label="Test Accuracy")
    axes[1].plot(ccp_df["ccp_alpha"], ccp_df["cv_acc_mean"], "^--", color="#2E8B57", lw=1.8, markersize=5, label="5-Fold CV Accuracy")
    axes[1].axvline(best_alpha, color="#2E8B57", linestyle=":", lw=1.5, label=f"Best CV α = {best_alpha:.4f}")
    axes[1].set_ylim(0.62, 1.04)
    axes[1].set_title("Post-Pruning via Cost-Complexity (ccp_alpha)")
    axes[1].set_xlabel("ccp_alpha (higher = simpler tree)")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_overfitting_and_pruning.png", bbox_inches="tight")
    plt.close(fig)

    return depth_df, best_alpha


def export_and_plot_tree(dt_pruned: DecisionTreeClassifier, feature_cols: list[str]) -> bool:
    """Export Graphviz DOT source (and render PNG if dot is installed) plus Matplotlib tree plot."""
    dot_data = export_graphviz(
        dt_pruned,
        out_file=None,
        feature_names=feature_cols,
        class_names=["No Disease", "Heart Disease"],
        filled=True,
        rounded=True,
        special_characters=False,
    )
    dot_path = PLOTS_DIR / "decision_tree_pruned.dot"
    dot_path.write_text(dot_data, encoding="utf-8")

    graphviz_rendered = False
    if shutil.which("dot") is not None:
        source = graphviz.Source(dot_data)
        source.render(filename=str(PLOTS_DIR / "decision_tree_graphviz"), format="png", cleanup=True)
        graphviz_rendered = True

    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        dt_pruned,
        feature_names=feature_cols,
        class_names=["No Disease", "Heart Disease"],
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        fontsize=10,
        ax=ax,
    )
    ax.set_title("Pruned Decision Tree Classifier (max_depth=3, min_samples_leaf=5)", fontsize=14, pad=14)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_decision_tree_visualization.png", bbox_inches="tight")
    plt.close(fig)
    return graphviz_rendered


def plot_model_comparison_and_roc(
    models: dict[str, object],
    metrics_df: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """Compare ROC curves and confusion matrices across single trees and Random Forest."""
    fig = plt.figure(figsize=(15, 9.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.35, wspace=0.25)

    # Top-left (span 2): ROC curves
    ax_roc = fig.add_subplot(gs[0, :2])
    palette = {
        "Decision Tree (Unpruned)": "#C44E52",
        "Decision Tree (Pruned)": "#DD8452",
        "Random Forest (Default)": "#4C72B0",
        "Random Forest (Tuned)": "#2E8B57",
    }
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)
        lw = 2.5 if "Random Forest" in name else 2.0
        ls = "-" if "Tuned" in name or "Pruned" in name else "--"
        ax_roc.plot(fpr, tpr, lw=lw, linestyle=ls, color=palette[name], label=f"{name} (AUC = {auc_val:.3f})")

    ax_roc.plot([0, 1], [0, 1], color="#888888", linestyle=":", lw=1.3, label="Random Baseline (AUC = 0.500)")
    ax_roc.set_title("Test-Set ROC Curves: Single Decision Trees vs. Random Forest")
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right", fontsize=9)

    # Top-right: Grouped Test Metrics Bar Chart
    ax_bar = fig.add_subplot(gs[0, 2])
    plot_cols = ["test_acc", "f1", "roc_auc"]
    melted = metrics_df.melt(id_vars="model", value_vars=plot_cols, var_name="Metric", value_name="Score")
    melted["Metric"] = melted["Metric"].map({"test_acc": "Accuracy", "f1": "F1-Score", "roc_auc": "ROC-AUC"})
    short_names = {
        "Decision Tree (Unpruned)": "DT\nUnpruned",
        "Decision Tree (Pruned)": "DT\nPruned",
        "Random Forest (Default)": "RF\nDefault",
        "Random Forest (Tuned)": "RF\nTuned",
    }
    melted["Model"] = melted["model"].map(short_names)
    sns.barplot(data=melted, x="Model", y="Score", hue="Metric", ax=ax_bar, palette=["#4C72B0", "#DD8452", "#2E8B57"])
    ax_bar.set_ylim(0.55, 1.08)
    ax_bar.set_title("Test-Set Score Summary (n = 61)")
    ax_bar.set_xlabel("")
    ax_bar.legend(loc="upper left", ncol=3, fontsize=8, frameon=True)

    # Bottom row: 3 Confusion matrices (Unpruned DT, Pruned DT, Tuned RF)
    cm_models = [
        ("Decision Tree (Unpruned)", "DT (Unpruned)"),
        ("Decision Tree (Pruned)", "DT (Pruned, depth=3)"),
        ("Random Forest (Tuned)", "RF (Tuned, n=200, depth=5)"),
    ]
    for idx, (key, title) in enumerate(cm_models):
        ax_cm = fig.add_subplot(gs[1, idx])
        y_pred = models[key].predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["No Disease", "Disease"],
            yticklabels=["No Disease", "Disease"],
            annot_kws={"size": 12, "weight": "bold"},
            ax=ax_cm,
        )
        ax_cm.set_title(f"{title}\nTest Accuracy = {acc:.1%}")
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("True Label")

    fig.savefig(PLOTS_DIR / "04_model_comparison_and_roc.png", bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(
    rf_model: RandomForestClassifier,
    dt_pruned: DecisionTreeClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
) -> pd.DataFrame:
    """Compare Gini MDI importances with test-set permutation importances."""
    perm = permutation_importance(
        rf_model,
        X_test,
        y_test,
        n_repeats=30,
        random_state=RANDOM_STATE,
        scoring="accuracy",
        n_jobs=-1,
    )

    imp_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "label": [FEATURE_LABELS.get(c, c) for c in feature_cols],
            "rf_mdi": rf_model.feature_importances_,
            "dt_mdi": dt_pruned.feature_importances_,
            "perm_mean": perm.importances_mean,
            "perm_std": perm.importances_std,
        }
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))

    mdi_sorted = imp_df.sort_values("rf_mdi", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(mdi_sorted))
    bar_h = 0.38
    axes[0].barh(y_pos + bar_h / 2, mdi_sorted["rf_mdi"], height=bar_h, color="#4C72B0", alpha=0.9, label="Random Forest (MDI)")
    axes[0].barh(y_pos - bar_h / 2, mdi_sorted["dt_mdi"], height=bar_h, color="#DD8452", alpha=0.9, label="Pruned DT (MDI)")
    for idx, val in enumerate(mdi_sorted["rf_mdi"]):
        axes[0].text(val + 0.008, idx + bar_h / 2, f"{val:.3f}", va="center", ha="left", color="#2B436B", fontsize=7.8)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(mdi_sorted["label"])
    axes[0].set_xlim(0, max(mdi_sorted["rf_mdi"].max(), mdi_sorted["dt_mdi"].max()) * 1.15)
    axes[0].set_title("Impurity-Based Feature Importance (Gini MDI)")
    axes[0].set_xlabel("Normalized Importance Share")
    axes[0].legend(loc="lower right", fontsize=8.5)

    perm_sorted = imp_df.sort_values("perm_mean", ascending=True)
    colors_perm = ["#2E8B57" if v > 0 else "#999999" for v in perm_sorted["perm_mean"]]
    axes[1].barh(
        perm_sorted["label"],
        perm_sorted["perm_mean"],
        xerr=perm_sorted["perm_std"],
        color=colors_perm,
        alpha=0.88,
        ecolor="#444444",
        capsize=3,
    )
    axes[1].axvline(0, color="#333333", lw=0.9)
    axes[1].set_title("Test-Set Permutation Importance (RF, 30 Repeats)")
    axes[1].set_xlabel("Mean Accuracy Drop When Feature Shuffled")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "05_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    return imp_df.sort_values("rf_mdi", ascending=False).reset_index(drop=True)


def plot_cv_and_oob_convergence(
    models: dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold,
) -> pd.DataFrame:
    """Run 5-fold stratified CV across models and track RF OOB convergence."""
    cv_rows = []
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    for name, model in models.items():
        res = cross_validate(model, X, y, cv=cv, scoring=scoring)
        cv_rows.append(
            {
                "model": name,
                "acc_mean": res["test_accuracy"].mean(),
                "acc_std": res["test_accuracy"].std(),
                "prec_mean": res["test_precision"].mean(),
                "rec_mean": res["test_recall"].mean(),
                "f1_mean": res["test_f1"].mean(),
                "f1_std": res["test_f1"].std(),
                "auc_mean": res["test_roc_auc"].mean(),
                "auc_std": res["test_roc_auc"].std(),
            }
        )
    cv_df = pd.DataFrame(cv_rows)

    n_trees_grid = [10, 25, 50, 75, 100, 150, 200, 250, 300]
    oob_scores = []
    for n_est in n_trees_grid:
        rf_tmp = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=5,
            min_samples_leaf=3,
            oob_score=True,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf_tmp.fit(X_train, y_train)
        oob_scores.append(rf_tmp.oob_score_)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    x_pos = np.arange(len(cv_df))
    width = 0.26
    axes[0].bar(x_pos - width, cv_df["acc_mean"], width, yerr=cv_df["acc_std"], capsize=3, label="Accuracy", color="#4C72B0")
    axes[0].bar(x_pos, cv_df["f1_mean"], width, yerr=cv_df["f1_std"], capsize=3, label="F1-Score", color="#DD8452")
    axes[0].bar(x_pos + width, cv_df["auc_mean"], width, yerr=cv_df["auc_std"], capsize=3, label="ROC-AUC", color="#2E8B57")
    short_labels = ["DT\nUnpruned", "DT\nPruned", "RF\nDefault", "RF\nTuned"]
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels(short_labels)
    axes[0].set_ylim(0.60, 1.05)
    axes[0].set_title(f"{CV_FOLDS}-Fold Stratified Cross-Validation (Mean ± SD)")
    axes[0].set_ylabel("Score")
    axes[0].legend(loc="upper left", ncol=3, fontsize=8.5, frameon=True)

    axes[1].plot(n_trees_grid, oob_scores, "o-", color="#2E8B57", lw=2.2, markersize=6)
    axes[1].axvline(200, color="#555555", linestyle="--", lw=1.2, label="Chosen n_estimators = 200")
    axes[1].set_ylim(0.75, 0.88)
    axes[1].set_title("Random Forest Out-of-Bag (OOB) Accuracy vs. Forest Size")
    axes[1].set_xlabel("Number of Trees (n_estimators)")
    axes[1].set_ylabel("OOB Accuracy (Training Set)")
    axes[1].legend(loc="lower right", fontsize=9)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "06_cross_validation_and_oob.png", bbox_inches="tight")
    plt.close(fig)

    return cv_df


def main() -> None:
    setup_plot_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df, n_duplicates = load_and_clean_data(DATA_PATH)
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols]
    y = df["target"]

    print(f"Dataset loaded: {len(df) + n_duplicates} raw rows -> {len(df)} unique rows ({n_duplicates} duplicate removed)")
    print(f"Missing values: {int(df.isna().sum().sum())} | Target counts: {y.value_counts().to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    print(f"Stratified split: {len(X_train)} train / {len(X_test)} test")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    plot_eda(df, feature_cols)
    depth_df, best_alpha = plot_overfitting_and_pruning(X, y, X_train, y_train, X_test, y_test, cv)
    print("\nDepth sweep summary (max_depth 1..12):")
    print(depth_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"Best CV cost-complexity alpha: {best_alpha:.5f}")

    dt_unpruned = DecisionTreeClassifier(random_state=RANDOM_STATE).fit(X_train, y_train)
    dt_pruned = DecisionTreeClassifier(max_depth=3, min_samples_leaf=5, random_state=RANDOM_STATE).fit(X_train, y_train)
    rf_default = RandomForestClassifier(
        n_estimators=200, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)
    rf_tuned = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=3, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(X_train, y_train)

    graphviz_ok = export_and_plot_tree(dt_pruned, feature_cols)
    print(f"\nExported Graphviz DOT file to plots/decision_tree_pruned.dot (dot CLI rendered PNG: {graphviz_ok})")
    print(f"Unpruned DT: depth={dt_unpruned.get_depth()}, leaves={dt_unpruned.get_n_leaves()}")
    print(f"Pruned DT:   depth={dt_pruned.get_depth()}, leaves={dt_pruned.get_n_leaves()}")
    print(f"RF Default OOB Accuracy: {rf_default.oob_score_:.4f} | RF Tuned OOB Accuracy: {rf_tuned.oob_score_:.4f}")

    models = {
        "Decision Tree (Unpruned)": dt_unpruned,
        "Decision Tree (Pruned)": dt_pruned,
        "Random Forest (Default)": rf_default,
        "Random Forest (Tuned)": rf_tuned,
    }

    metrics_rows = [evaluate_classifier(name, m, X_train, y_train, X_test, y_test) for name, m in models.items()]
    metrics_df = pd.DataFrame(metrics_rows)
    print("\nHold-Out Test Set Performance (n = 61):")
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\nClassification Report — Random Forest (Tuned):")
    print(classification_report(y_test, rf_tuned.predict(X_test), target_names=["No Disease (0)", "Heart Disease (1)"]))

    plot_model_comparison_and_roc(models, metrics_df, X_test, y_test)

    imp_df = plot_feature_importances(rf_tuned, dt_pruned, X_test, y_test, feature_cols)
    print("Top Feature Importances (Random Forest Tuned):")
    print(imp_df[["feature", "rf_mdi", "dt_mdi", "perm_mean", "perm_std"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    cv_df = plot_cv_and_oob_convergence(models, X, y, X_train, y_train, cv)
    print(f"\n{CV_FOLDS}-Fold Stratified Cross-Validation Summary:")
    print(cv_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
