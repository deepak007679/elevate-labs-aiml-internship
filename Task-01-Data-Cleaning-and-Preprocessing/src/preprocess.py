"""Core data cleaning, imputation, encoding, outlier removal, and scaling utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


NUMERIC_CONTINUOUS_COLS = ["Age", "Fare", "Family_Size"]
OUTLIER_CHECK_COLS = ["Age", "Fare"]


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a CSV dataset into a DataFrame."""
    return pd.read_csv(path)


def audit_dataset(df: pd.DataFrame, target_col: str = "Survived") -> dict[str, Any]:
    """Return a structured data quality audit summary for the raw dataset."""
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    missing_summary = {
        col: {"count": int(missing_counts[col]), "percent": float(missing_pct[col])}
        for col in df.columns
        if missing_counts[col] > 0
    }

    target_dist = {}
    if target_col in df.columns:
        counts = df[target_col].value_counts().to_dict()
        pcts = (df[target_col].value_counts(normalize=True) * 100).round(2).to_dict()
        target_dist = {
            str(k): {"count": int(counts[k]), "percent": float(pcts[k])}
            for k in sorted(counts.keys())
        }

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_summary": missing_summary,
        "total_missing_cells": int(missing_counts.sum()),
        "target_distribution": target_dist,
    }


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and preserve missingness signal from Cabin.

    Strategy:
    - Cabin (~77% missing): extract binary `Has_Cabin` flag and `Deck` letter
      before dropping raw `Cabin` in feature engineering.
    - Age (~20% missing): group-wise median imputation by `(Pclass, Sex)`
      with global median fallback.
    - Embarked (<1% missing): mode imputation.
    - Fare (if missing): median imputation by `Pclass` with global fallback.
    """
    cleaned = df.copy()

    if "Cabin" in cleaned.columns:
        cleaned["Has_Cabin"] = cleaned["Cabin"].notna().astype(int)
        cleaned["Deck"] = (
            cleaned["Cabin"]
            .astype(str)
            .where(cleaned["Cabin"].notna(), "Unknown")
            .str[0]
        )
        # Replace 'U' produced from 'Unknown'[0] back to 'Unknown'
        cleaned["Deck"] = cleaned["Deck"].where(cleaned["Cabin"].notna(), "Unknown")

    if "Age" in cleaned.columns:
        group_medians = cleaned.groupby(["Pclass", "Sex"])["Age"].transform("median")
        cleaned["Age"] = cleaned["Age"].fillna(group_medians).fillna(cleaned["Age"].median())

    if "Embarked" in cleaned.columns and cleaned["Embarked"].isnull().any():
        cleaned["Embarked"] = cleaned["Embarked"].fillna(cleaned["Embarked"].mode()[0])

    if "Fare" in cleaned.columns and cleaned["Fare"].isnull().any():
        fare_medians = cleaned.groupby("Pclass")["Fare"].transform("median")
        cleaned["Fare"] = cleaned["Fare"].fillna(fare_medians).fillna(cleaned["Fare"].median())

    return cleaned


def _extract_title(name_series: pd.Series) -> pd.Series:
    """Extract normalized honorific titles from passenger names."""
    titles = name_series.str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    title_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
    }
    titles = titles.replace(title_map)
    common_titles = {"Mr", "Miss", "Mrs", "Master"}
    return titles.where(titles.isin(common_titles), "Rare")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain features and drop high-cardinality identifier columns."""
    featured = df.copy()

    if "Name" in featured.columns:
        featured["Title"] = _extract_title(featured["Name"])

    if {"SibSp", "Parch"}.issubset(featured.columns):
        featured["Family_Size"] = featured["SibSp"] + featured["Parch"] + 1
        featured["Is_Alone"] = (featured["Family_Size"] == 1).astype(int)

    drop_cols = [c for c in ["PassengerId", "Name", "Ticket", "Cabin"] if c in featured.columns]
    return featured.drop(columns=drop_cols)


def encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode binary and nominal categorical variables into numeric columns."""
    encoded = df.copy()

    if "Sex" in encoded.columns:
        encoded["Sex"] = encoded["Sex"].map({"male": 0, "female": 1}).astype(int)

    nominal_cols = [c for c in ["Embarked", "Title", "Deck"] if c in encoded.columns]
    if nominal_cols:
        encoded = pd.get_dummies(encoded, columns=nominal_cols, drop_first=True, dtype=int)

    return encoded


def detect_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str],
    factor: float = 1.5,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute IQR bounds and outlier mask across the specified numeric columns."""
    report_rows: list[dict[str, Any]] = []
    combined_outlier_mask = pd.Series(False, index=df.index)

    for col in columns:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - factor * iqr
        upper = q3 + factor * iqr
        col_mask = (df[col] < lower) | (df[col] > upper)
        combined_outlier_mask = combined_outlier_mask | col_mask

        report_rows.append(
            {
                "feature": col,
                "q1": round(q1, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "lower_bound": round(lower, 4),
                "upper_bound": round(upper, 4),
                "outlier_count": int(col_mask.sum()),
                "outlier_percent": round(float(col_mask.mean() * 100), 2),
            }
        )

    return pd.DataFrame(report_rows), combined_outlier_mask


def remove_outliers_iqr(
    df: pd.DataFrame,
    columns: list[str],
    factor: float = 1.5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Remove rows flagged as IQR outliers in any of the given columns."""
    report_df, outlier_mask = detect_outliers_iqr(df, columns=columns, factor=factor)
    filtered_df = df.loc[~outlier_mask].reset_index(drop=True)
    return filtered_df, report_df


def scale_numeric_features(
    df: pd.DataFrame,
    columns: list[str],
    method: str = "standard",
) -> tuple[pd.DataFrame, StandardScaler | MinMaxScaler]:
    """Scale specified numeric columns using StandardScaler or MinMaxScaler."""
    scaled = df.copy()
    valid_cols = [c for c in columns if c in scaled.columns]

    if method == "standard":
        scaler: StandardScaler | MinMaxScaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"Unsupported scaling method: {method!r}. Use 'standard' or 'minmax'.")

    scaled[valid_cols] = scaler.fit_transform(scaled[valid_cols])
    return scaled, scaler
