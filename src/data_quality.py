"""Data quality diagnostics: missingness, duplicates, types, outliers, and redundancy."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.config import REDUNDANT_COLUMN_MAP


def summarize_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Return missing counts and percentages for every column, ordered descending."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        return pd.DataFrame(columns=["column", "dtype", "missing_count", "missing_pct", "present_count"])

    total = len(df)
    rows = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        rows.append(
            {
                "column": str(col),
                "dtype": str(df[col].dtype),
                "missing_count": missing_count,
                "missing_pct": round(100.0 * missing_count / total, 2),
                "present_count": int(total - missing_count),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values(["missing_count", "column"], ascending=[False, True])
        .reset_index(drop=True)
    )


def summarize_duplicates(df: pd.DataFrame) -> dict[str, Any]:
    """Audit exact duplicate rows without dropping any records."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        return {
            "total_rows": 0,
            "duplicate_extra_rows": 0,
            "duplicate_extra_pct": 0.0,
            "rows_in_duplicate_groups": 0,
            "distinct_duplicate_profiles": 0,
            "duplicate_profiles_sample": [],
        }

    dup_extra_mask = df.duplicated(keep="first")
    dup_all_mask = df.duplicated(keep=False)
    extra_count = int(dup_extra_mask.sum())
    all_count = int(dup_all_mask.sum())

    if all_count > 0:
        grouped = (
            df.loc[dup_all_mask]
            .astype("object")
            .fillna("<NA>")
            .groupby(list(df.columns), dropna=False)
            .size()
            .reset_index(name="occurrences")
            .sort_values("occurrences", ascending=False)
        )
        distinct_profiles = int(len(grouped))
        sample_cols = [c for c in ("pclass", "sex", "age", "fare", "embarked", "deck", "survived", "occurrences") if c in grouped.columns]
        sample = grouped[sample_cols].head(5).to_dict(orient="records")
    else:
        distinct_profiles = 0
        sample = []

    return {
        "total_rows": int(len(df)),
        "duplicate_extra_rows": extra_count,
        "duplicate_extra_pct": round(100.0 * extra_count / len(df), 2),
        "rows_in_duplicate_groups": all_count,
        "distinct_duplicate_profiles": distinct_profiles,
        "duplicate_profiles_sample": sample,
    }


def detect_iqr_outliers(df: pd.DataFrame, columns: tuple[str, ...] = ("age", "fare", "sibsp", "parch")) -> list[dict[str, Any]]:
    """Compute Tukey 1.5*IQR outlier diagnostics for selected numeric columns."""
    results: list[dict[str, Any]] = []
    for col in columns:
        if col not in df.columns:
            continue
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = float(series.quantile(0.25))
        median = float(series.median())
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        low_count = int((series < lower).sum())
        high_count = int((series > upper).sum())
        results.append(
            {
                "column": col,
                "n": int(len(series)),
                "min": round(float(series.min()), 4),
                "q1": round(q1, 4),
                "median": round(median, 4),
                "q3": round(q3, 4),
                "max": round(float(series.max()), 4),
                "iqr": round(iqr, 4),
                "lower_fence": round(lower, 4),
                "upper_fence": round(upper, 4),
                "outliers_below": low_count,
                "outliers_above": high_count,
                "outliers_total": low_count + high_count,
                "outliers_pct": round(100.0 * (low_count + high_count) / len(series), 2),
            }
        )
    return results


def summarize_categorical_distributions(
    df: pd.DataFrame,
    columns: tuple[str, ...] = ("sex", "pclass", "embarked", "deck", "who", "alone"),
) -> dict[str, list[dict[str, Any]]]:
    """Return value counts and percentages (including missing values) for key categorical columns."""
    distributions: dict[str, list[dict[str, Any]]] = {}
    total = len(df)
    if total == 0:
        return distributions
    for col in columns:
        if col not in df.columns:
            continue
        counts = df[col].astype("object").where(df[col].notna(), "Missing").value_counts(dropna=False)
        distributions[col] = [
            {
                "value": str(label),
                "count": int(cnt),
                "pct": round(100.0 * int(cnt) / total, 2),
            }
            for label, cnt in counts.items()
        ]
    return distributions


def verify_redundant_columns(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Verify exact deterministic relationships between mirrored/derived columns in the raw table."""
    checks: list[dict[str, Any]] = []
    if {"pclass", "class"}.issubset(df.columns):
        mapped = df["pclass"].map({1: "First", 2: "Second", 3: "Third"})
        mismatches = int((mapped != df["class"].astype(str)).sum())
        checks.append({"column": "class", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["class"]})
    if {"survived", "alive"}.issubset(df.columns):
        mapped = df["survived"].map({0: "no", 1: "yes"})
        mismatches = int((mapped != df["alive"].astype(str)).sum())
        checks.append({"column": "alive", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["alive"]})
    if {"embarked", "embark_town"}.issubset(df.columns):
        mapped = df["embarked"].map({"C": "Cherbourg", "Q": "Queenstown", "S": "Southampton"})
        both_na = mapped.isna() & df["embark_town"].isna()
        mismatches = int((~both_na & (mapped != df["embark_town"])).sum())
        checks.append({"column": "embark_town", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["embark_town"]})
    if {"sibsp", "parch", "alone"}.issubset(df.columns):
        derived = (df["sibsp"] + df["parch"]) == 0
        mismatches = int((derived != df["alone"].astype(bool)).sum())
        checks.append({"column": "alone", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["alone"]})
    if {"sex", "age", "who"}.issubset(df.columns):
        derived_who = df.apply(
            lambda r: "child" if (pd.notna(r["age"]) and r["age"] < 16) else ("man" if r["sex"] == "male" else "woman"),
            axis=1,
        )
        mismatches = int((derived_who != df["who"].astype(str)).sum())
        checks.append({"column": "who", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["who"]})
    if {"sex", "age", "adult_male"}.issubset(df.columns):
        derived_adult_male = (df["sex"] == "male") & ~(df["age"].notna() & (df["age"] < 16))
        mismatches = int((derived_adult_male != df["adult_male"].astype(bool)).sum())
        checks.append({"column": "adult_male", "mismatches": mismatches, "note": REDUNDANT_COLUMN_MAP["adult_male"]})
    return checks


def run_data_quality_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Run the complete data quality audit on the raw DataFrame."""
    missing_df = summarize_missing_values(df)
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    bool_cols = [c for c in df.columns if pd.api.types.is_bool_dtype(df[c])]
    cat_cols = [c for c in df.columns if c not in numeric_cols]
    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_columns": [c for c in numeric_cols if c not in bool_cols],
        "boolean_columns": bool_cols,
        "categorical_columns": cat_cols,
        "missing_values": missing_df.to_dict(orient="records"),
        "columns_with_missing": int((missing_df["missing_count"] > 0).sum()) if not missing_df.empty else 0,
        "duplicates": summarize_duplicates(df),
        "iqr_outliers": detect_iqr_outliers(df),
        "categorical_distributions": summarize_categorical_distributions(df),
        "redundant_columns": verify_redundant_columns(df),
    }
