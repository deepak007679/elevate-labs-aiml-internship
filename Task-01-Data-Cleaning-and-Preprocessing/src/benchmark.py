"""Leak-free cross-validation benchmark demonstrating preprocessing impact on ML models."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from src.preprocess import (
    NUMERIC_CONTINUOUS_COLS,
    OUTLIER_CHECK_COLS,
    detect_outliers_iqr,
    encode_categorical_features,
    engineer_features,
    handle_missing_values,
)


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def _preprocess_fold(
    train_raw: pd.DataFrame,
    val_raw: pd.DataFrame,
    drop_train_outliers: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Fit imputation/encoding/scaling strictly on train_raw and transform val_raw."""
    tr = train_raw.copy()
    va = val_raw.copy()

    # Compute fold-level imputation stats on train only
    age_medians = tr.groupby(["Pclass", "Sex"])["Age"].median()
    global_age_median = float(tr["Age"].median())
    embarked_mode = str(tr["Embarked"].mode()[0])
    fare_medians = tr.groupby("Pclass")["Fare"].median()
    global_fare_median = float(tr["Fare"].median())

    for frame in (tr, va):
        frame["Has_Cabin"] = frame["Cabin"].notna().astype(int)
        frame["Deck"] = frame["Cabin"].astype(str).where(frame["Cabin"].notna(), "Unknown").str[0]
        frame["Deck"] = frame["Deck"].where(frame["Cabin"].notna(), "Unknown")

        mapped_age = frame.set_index(["Pclass", "Sex"]).index.map(age_medians)
        frame["Age"] = frame["Age"].fillna(pd.Series(mapped_age, index=frame.index)).fillna(global_age_median)
        frame["Embarked"] = frame["Embarked"].fillna(embarked_mode)

        mapped_fare = frame["Pclass"].map(fare_medians)
        frame["Fare"] = frame["Fare"].fillna(mapped_fare).fillna(global_fare_median)

    tr_feat = encode_categorical_features(engineer_features(tr))
    va_feat = encode_categorical_features(engineer_features(va))

    y_tr = tr_feat.pop("Survived")
    y_va = va_feat.pop("Survived")

    # Align validation columns to training columns
    va_feat = va_feat.reindex(columns=tr_feat.columns, fill_value=0)

    if drop_train_outliers:
        _, outlier_mask = detect_outliers_iqr(tr_feat, columns=OUTLIER_CHECK_COLS, factor=1.5)
        tr_feat = tr_feat.loc[~outlier_mask].reset_index(drop=True)
        y_tr = y_tr.loc[~outlier_mask].reset_index(drop=True)

    return tr_feat, y_tr, va_feat, y_va


def run_preprocessing_benchmark(raw_df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Compare downstream 5-fold Stratified CV performance across preprocessing stages."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    stages = [
        "1. Minimal Raw (Numeric Only)",
        "2. Cleaned + Encoded (Unscaled)",
        "3. Full Pipeline (+ StandardScaler)",
        "4. Full Pipeline (+ IQR Outlier Removal)",
    ]
    models = {
        "LogisticRegression": lambda: LogisticRegression(max_iter=1000, random_state=42),
        "KNN (k=7)": lambda: KNeighborsClassifier(n_neighbors=7),
        "RandomForest": lambda: RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    }

    records: list[dict[str, Any]] = []

    for stage in stages:
        for model_name, model_fn in models.items():
            fold_metrics: list[dict[str, float]] = []

            for train_idx, val_idx in skf.split(raw_df, raw_df["Survived"]):
                tr_raw = raw_df.iloc[train_idx].copy()
                va_raw = raw_df.iloc[val_idx].copy()

                if stage == "1. Minimal Raw (Numeric Only)":
                    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
                    medians = tr_raw[num_cols].median()
                    X_tr = tr_raw[num_cols].fillna(medians)
                    y_tr = tr_raw["Survived"]
                    X_va = va_raw[num_cols].fillna(medians)
                    y_va = va_raw["Survived"]
                else:
                    drop_out = stage == "4. Full Pipeline (+ IQR Outlier Removal)"
                    X_tr, y_tr, X_va, y_va = _preprocess_fold(
                        tr_raw, va_raw, drop_train_outliers=drop_out
                    )
                    if stage in (
                        "3. Full Pipeline (+ StandardScaler)",
                        "4. Full Pipeline (+ IQR Outlier Removal)",
                    ):
                        scale_cols = [c for c in NUMERIC_CONTINUOUS_COLS if c in X_tr.columns]
                        scaler = StandardScaler()
                        X_tr = X_tr.copy()
                        X_va = X_va.copy()
                        X_tr[scale_cols] = scaler.fit_transform(X_tr[scale_cols])
                        X_va[scale_cols] = scaler.transform(X_va[scale_cols])

                clf = model_fn()
                clf.fit(X_tr, y_tr)
                y_pred = clf.predict(X_va)
                y_prob = clf.predict_proba(X_va)[:, 1]
                fold_metrics.append(_evaluate_predictions(y_va.to_numpy(), y_pred, y_prob))

            metrics_df = pd.DataFrame(fold_metrics)
            records.append(
                {
                    "stage": stage,
                    "model": model_name,
                    "accuracy_mean": round(float(metrics_df["accuracy"].mean() * 100), 2),
                    "accuracy_std": round(float(metrics_df["accuracy"].std() * 100), 2),
                    "f1_mean": round(float(metrics_df["f1"].mean() * 100), 2),
                    "roc_auc_mean": round(float(metrics_df["roc_auc"].mean() * 100), 2),
                }
            )

    return pd.DataFrame(records)
