"""Unit tests for the Elevate Labs Task 1 preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.preprocess import (
    NUMERIC_CONTINUOUS_COLS,
    OUTLIER_CHECK_COLS,
    audit_dataset,
    encode_categorical_features,
    engineer_features,
    handle_missing_values,
    load_dataset,
    remove_outliers_iqr,
    scale_numeric_features,
)


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "titanic.csv"


@pytest.fixture(scope="module")
def raw_df():
    return load_dataset(DATA_PATH)


def test_raw_audit(raw_df):
    summary = audit_dataset(raw_df)
    assert summary["rows"] == 891
    assert summary["columns"] == 12
    assert summary["duplicate_rows"] == 0
    assert summary["missing_summary"]["Age"]["count"] == 177
    assert summary["missing_summary"]["Cabin"]["count"] == 687
    assert summary["missing_summary"]["Embarked"]["count"] == 2


def test_no_missing_values_after_cleaning(raw_df):
    cleaned = encode_categorical_features(engineer_features(handle_missing_values(raw_df)))
    assert int(cleaned.isnull().sum().sum()) == 0
    assert cleaned.shape[0] == 891
    assert all(np.issubdtype(dtype, np.number) for dtype in cleaned.dtypes)


def test_iqr_outlier_removal_reduces_bounds(raw_df):
    cleaned = encode_categorical_features(engineer_features(handle_missing_values(raw_df)))
    filtered, report = remove_outliers_iqr(cleaned, columns=OUTLIER_CHECK_COLS, factor=1.5)
    assert len(filtered) < len(cleaned)
    assert set(report["feature"]) == set(OUTLIER_CHECK_COLS)
    for _, row in report.iterrows():
        col = row["feature"]
        assert filtered[col].min() >= row["lower_bound"]
        assert filtered[col].max() <= row["upper_bound"]


def test_scaling_standard_and_minmax(raw_df):
    cleaned = encode_categorical_features(engineer_features(handle_missing_values(raw_df)))
    filtered, _ = remove_outliers_iqr(cleaned, columns=OUTLIER_CHECK_COLS, factor=1.5)

    std_df, _ = scale_numeric_features(filtered, columns=NUMERIC_CONTINUOUS_COLS, method="standard")
    for col in NUMERIC_CONTINUOUS_COLS:
        assert abs(float(std_df[col].mean())) < 1e-9
        assert abs(float(std_df[col].std(ddof=0)) - 1.0) < 1e-9

    mm_df, _ = scale_numeric_features(filtered, columns=NUMERIC_CONTINUOUS_COLS, method="minmax")
    for col in NUMERIC_CONTINUOUS_COLS:
        assert float(mm_df[col].min()) == pytest.approx(0.0)
        assert float(mm_df[col].max()) == pytest.approx(1.0)
