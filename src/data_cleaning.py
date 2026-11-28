"""Load, validate, clean, and save the UCI student performance data."""

from pathlib import Path
import json

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "student_performance.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "cleaned_student_data.csv"
GRADE_COLUMNS = ("G1", "G2", "G3")


def load_and_clean_data(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Clean the semicolon-delimited UCI file and return the frame and audit."""
    raw_path = Path(raw_path)
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {raw_path}. See README.md for the UCI source."
        )

    frame = pd.read_csv(raw_path, sep=";", quotechar='"')
    if "G3" not in frame.columns:
        raise ValueError("The source dataset must include the final-grade target G3.")

    original_shape = frame.shape
    missing_before = frame.isna().sum().to_dict()
    duplicate_count = int(frame.duplicated().sum())
    frame = frame.drop_duplicates().copy()

    for column in GRADE_COLUMNS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            invalid = frame[column].notna() & ~frame[column].between(0, 20)
            if invalid.any():
                raise ValueError(f"{column} contains grades outside the documented 0-20 range.")

    frame = frame.dropna(subset=["G3"]).copy()
    numeric_columns = frame.select_dtypes(include=np.number).columns.tolist()
    categorical_columns = frame.select_dtypes(exclude=np.number).columns.tolist()

    for column in numeric_columns:
        if frame[column].isna().any():
            frame[column] = frame[column].fillna(frame[column].median())
    for column in categorical_columns:
        if frame[column].isna().any():
            modes = frame[column].mode(dropna=True)
            if modes.empty:
                raise ValueError(f"Cannot impute categorical column {column}: no non-missing values.")
            frame[column] = frame[column].fillna(modes.iloc[0])

    # Keep unusual but valid observations (for example, high absences) intact.
    outlier_counts = {}
    for column in numeric_columns:
        values = frame[column]
        q1, q3 = values.quantile([0.25, 0.75])
        spread = q3 - q1
        low, high = q1 - 1.5 * spread, q3 + 1.5 * spread
        outlier_counts[column] = int(((values < low) | (values > high)).sum())

    frame["GradeCategory"] = pd.cut(
        frame["G3"],
        bins=[-0.01, 9.99, 13.99, 16.99, 20],
        labels=["Fail (0-9)", "Pass (10-13)", "Good (14-16)", "Excellent (17-20)"],
        include_lowest=True,
    ).astype(str)

    clean_path = Path(clean_path)
    clean_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(clean_path, index=False)
    audit = {
        "raw_path": str(raw_path),
        "clean_path": str(clean_path),
        "original_shape": list(original_shape),
        "cleaned_shape": list(frame.shape),
        "missing_values_before": {key: int(value) for key, value in missing_before.items()},
        "duplicates_removed": duplicate_count,
        "missing_values_after": {key: int(value) for key, value in frame.isna().sum().items()},
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "outlier_counts_iqr": outlier_counts,
        "outlier_policy": "Flag with the 1.5*IQR rule; retain valid observations.",
    }
    audit_path = PROJECT_ROOT / "reports" / "data_quality_summary.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return frame, audit


if __name__ == "__main__":
    cleaned, quality = load_and_clean_data()
    print(f"Original shape: {quality['original_shape']}")
    print(f"Cleaned shape:  {quality['cleaned_shape']}")
    print(f"Duplicates removed: {quality['duplicates_removed']}")
    print(f"Saved cleaned data to: {CLEAN_DATA_PATH}")
