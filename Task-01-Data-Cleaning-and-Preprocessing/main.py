"""End-to-end runner for Elevate Labs AI & ML Internship — Task 1."""

from __future__ import annotations

import json
from pathlib import Path

from src.benchmark import run_preprocessing_benchmark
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
from src.visualize import (
    plot_correlation_and_model_impact,
    plot_eda_overview,
    plot_missing_values,
    plot_outliers_before_after,
    plot_scaling_comparison,
)


ROOT_DIR = Path(__file__).resolve().parent
RAW_CSV = ROOT_DIR / "data" / "raw" / "titanic.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
PLOTS_DIR = ROOT_DIR / "assets" / "plots"


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & Audit Raw Data
    raw_df = load_dataset(RAW_CSV)
    raw_audit = audit_dataset(raw_df)
    print("=== 1. RAW DATASET AUDIT ===")
    print(f"Shape: {raw_audit['rows']} rows x {raw_audit['columns']} columns | Duplicates: {raw_audit['duplicate_rows']}")
    print("Missing Values:", raw_audit["missing_summary"])
    print("Target Distribution:", raw_audit["target_distribution"])

    # 2. Handle Missing Values & Feature Engineering
    imputed_df = handle_missing_values(raw_df)
    featured_df = engineer_features(imputed_df)

    # 3. Encode Categorical Features
    encoded_df = encode_categorical_features(featured_df)
    encoded_df.to_csv(PROCESSED_DIR / "titanic_cleaned_encoded.csv", index=False)

    # 4. Outlier Detection & Removal (IQR)
    no_outliers_df, outlier_report = remove_outliers_iqr(encoded_df, columns=OUTLIER_CHECK_COLS, factor=1.5)
    no_outliers_df.to_csv(PROCESSED_DIR / "titanic_cleaned_no_outliers.csv", index=False)
    print("\n=== 2. IQR OUTLIER REPORT ===")
    print(outlier_report.to_string(index=False))
    print(f"Rows before outlier removal: {len(encoded_df)} -> after: {len(no_outliers_df)}")

    # 5. Feature Scaling (StandardScaler & MinMaxScaler)
    std_df, _ = scale_numeric_features(no_outliers_df, columns=NUMERIC_CONTINUOUS_COLS, method="standard")
    minmax_df, _ = scale_numeric_features(no_outliers_df, columns=NUMERIC_CONTINUOUS_COLS, method="minmax")
    std_df.to_csv(PROCESSED_DIR / "titanic_final_standardized.csv", index=False)
    minmax_df.to_csv(PROCESSED_DIR / "titanic_final_normalized.csv", index=False)

    # 6. Downstream ML Benchmark (Before vs After Preprocessing)
    benchmark_df = run_preprocessing_benchmark(raw_df)
    print("\n=== 3. DOWNSTREAM 5-FOLD STRATIFIED CV BENCHMARK ===")
    print(benchmark_df.to_string(index=False))

    # 7. Generate Plots
    plot_missing_values(raw_df, PLOTS_DIR / "01_missing_values_analysis.png")
    plot_eda_overview(raw_df, PLOTS_DIR / "02_eda_target_and_distributions.png")
    plot_outliers_before_after(encoded_df, no_outliers_df, OUTLIER_CHECK_COLS, PLOTS_DIR / "03_outliers_before_after_boxplots.png")
    plot_scaling_comparison(no_outliers_df, std_df, minmax_df, PLOTS_DIR / "04_scaling_comparison.png")
    plot_correlation_and_model_impact(encoded_df, benchmark_df, PLOTS_DIR / "05_correlation_and_model_impact.png")

    # Save structured JSON report
    report = {
        "raw_audit": raw_audit,
        "encoded_shape": list(encoded_df.shape),
        "encoded_columns": list(encoded_df.columns),
        "no_outliers_shape": list(no_outliers_df.shape),
        "outlier_report": outlier_report.to_dict(orient="records"),
        "benchmark": benchmark_df.to_dict(orient="records"),
    }
    (PROCESSED_DIR / "pipeline_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved processed CSVs to {PROCESSED_DIR}")
    print(f"Saved plots to {PLOTS_DIR}")


if __name__ == "__main__":
    main()
