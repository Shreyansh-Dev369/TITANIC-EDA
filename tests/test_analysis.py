"""Automated tests covering loading, data quality, engineering, statistics, and plots."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.analysis import (
    chi_square_association,
    compute_non_redundant_correlations,
    continuous_comparison_by_survival,
    run_full_analysis,
    survival_summary_by_group,
    wilson_confidence_interval,
)
from src.config import DATASET_SHA256, RAW_DATASET_PATH
from src.data_loader import load_titanic_data, validate_schema, verify_dataset_integrity
from src.data_quality import (
    detect_iqr_outliers,
    run_data_quality_audit,
    summarize_duplicates,
    summarize_missing_values,
)
from src.feature_engineering import (
    assign_age_group,
    assign_family_group,
    assign_fare_band,
    engineer_features,
)
from src.visualization import generate_all_figures


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return load_titanic_data(RAW_DATASET_PATH, verify_checksum=True)


@pytest.fixture(scope="module")
def enriched_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return engineer_features(raw_df)


class TestDataLoader:
    def test_raw_checksum_matches_documented_hash(self) -> None:
        info = verify_dataset_integrity(RAW_DATASET_PATH, DATASET_SHA256)
        assert info["matches_expected"] is True
        assert info["size_bytes"] == 57018

    def test_load_returns_expected_dimensions(self, raw_df: pd.DataFrame) -> None:
        assert raw_df.shape == (891, 15)

    def test_missing_file_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_titanic_data(tmp_path / "does_not_exist.csv")

    def test_empty_file_raises_value_error(self, tmp_path: Path) -> None:
        empty_csv = tmp_path / "empty.csv"
        empty_csv.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            load_titanic_data(empty_csv)

    def test_validate_schema_rejects_non_dataframe(self) -> None:
        with pytest.raises(TypeError, match="DataFrame"):
            validate_schema(["not", "a", "df"])  # type: ignore[arg-type]

    def test_validate_schema_rejects_empty_dataframe(self) -> None:
        with pytest.raises(ValueError, match="empty"):
            validate_schema(pd.DataFrame())

    def test_validate_schema_rejects_missing_columns(self, raw_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="fare"):
            validate_schema(raw_df.drop(columns=["fare"]))

    def test_validate_schema_rejects_invalid_survived_and_negative_fare(self, raw_df: pd.DataFrame) -> None:
        bad = raw_df.copy()
        bad.loc[0, "survived"] = 2
        with pytest.raises(ValueError, match="survived"):
            validate_schema(bad)

        bad_fare = raw_df.copy()
        bad_fare.loc[0, "fare"] = -5.0
        with pytest.raises(ValueError, match="fare"):
            validate_schema(bad_fare)

        bad_age = raw_df.copy()
        bad_age["age"] = bad_age["age"].astype("object")
        bad_age.loc[0, "age"] = "unknown"
        with pytest.raises(ValueError, match="age"):
            validate_schema(bad_age)


class TestDataQuality:
    def test_missing_values_counts_match_raw_data(self, raw_df: pd.DataFrame) -> None:
        summary = summarize_missing_values(raw_df).set_index("column")
        assert int(summary.loc["deck", "missing_count"]) == 688
        assert int(summary.loc["age", "missing_count"]) == 177
        assert int(summary.loc["embarked", "missing_count"]) == 2
        assert int(summary.loc["survived", "missing_count"]) == 0

    def test_missing_values_handles_empty_dataframe(self) -> None:
        result = summarize_missing_values(pd.DataFrame())
        assert result.empty

    def test_duplicates_detected_without_mutating_df(self, raw_df: pd.DataFrame) -> None:
        before_len = len(raw_df)
        dups = summarize_duplicates(raw_df)
        assert len(raw_df) == before_len
        assert dups["duplicate_extra_rows"] == 107
        assert dups["total_rows"] == 891

    def test_iqr_outliers_handles_missing_and_non_numeric_columns(self, raw_df: pd.DataFrame) -> None:
        outliers = detect_iqr_outliers(raw_df, columns=("fare", "nonexistent"))
        assert len(outliers) == 1
        assert outliers[0]["column"] == "fare"
        assert outliers[0]["outliers_above"] > 0

    def test_redundant_columns_have_zero_mismatches(self, raw_df: pd.DataFrame) -> None:
        audit = run_data_quality_audit(raw_df)
        assert all(item["mismatches"] == 0 for item in audit["redundant_columns"])
        assert len(audit["redundant_columns"]) == 6


class TestFeatureEngineering:
    def test_does_not_mutate_raw_dataframe(self, raw_df: pd.DataFrame) -> None:
        original_cols = list(raw_df.columns)
        enriched = engineer_features(raw_df)
        assert list(raw_df.columns) == original_cols
        assert "family_size" in enriched.columns
        assert len(enriched) == len(raw_df)

    def test_family_size_and_is_alone_match_raw_alone(self, enriched_df: pd.DataFrame) -> None:
        assert (enriched_df["family_size"] == enriched_df["sibsp"] + enriched_df["parch"] + 1).all()
        assert (enriched_df["is_alone"] == enriched_df["alone"]).all()

    def test_missing_age_preserved_explicitly(self, enriched_df: pd.DataFrame) -> None:
        assert int((enriched_df["age_group"] == "Missing age").sum()) == 177
        assert int(enriched_df["age_missing"].sum()) == 177

    def test_helper_edge_cases(self) -> None:
        assert assign_age_group(None) == "Missing age"
        assert assign_age_group(0.42) == "Child (0–12)"
        assert assign_age_group(15) == "Teen (13–17)"
        assert assign_age_group(65) == "Older Adult (60+)"
        with pytest.raises(ValueError, match="negative"):
            assign_age_group(-1)
        with pytest.raises(ValueError, match="at least 1"):
            assign_family_group(0)
        assert assign_fare_band(0) == "£0 (Zero fare)"
        assert assign_fare_band(None) == "Missing fare"
        with pytest.raises(ValueError, match="negative"):
            assign_fare_band(-10)

    def test_missing_required_column_raises(self, raw_df: pd.DataFrame) -> None:
        with pytest.raises(ValueError, match="sibsp"):
            engineer_features(raw_df.drop(columns=["sibsp"]))


class TestStatistics:
    def test_overall_survival_independent_recalculation(self, enriched_df: pd.DataFrame) -> None:
        analysis = run_full_analysis(enriched_df)
        ov = analysis["overall"]
        assert ov["total"] == 891
        assert ov["survived"] == 342
        assert ov["died"] == 549
        assert abs(ov["survival_pct"] - 38.38) < 0.01

    def test_wilson_interval_edge_cases(self) -> None:
        assert wilson_confidence_interval(0, 0) == (0.0, 0.0)
        lo, hi = wilson_confidence_interval(0, 10)
        assert lo == 0.0 and 0.0 < hi < 35.0
        with pytest.raises(ValueError, match="Invalid counts"):
            wilson_confidence_interval(12, 10)

    def test_survival_summary_zero_rows_and_missing_categories(self) -> None:
        empty = pd.DataFrame({"grp": pd.Series(dtype="object"), "survived": pd.Series(dtype="int64")})
        assert survival_summary_by_group(empty, "grp") == []

        sample = pd.DataFrame({"grp": ["A", None, "A"], "survived": [1, 0, 0]})
        rows = survival_summary_by_group(sample, "grp", include_missing=True)
        by_lbl = {r["group"]: r for r in rows}
        assert by_lbl["A"]["total"] == 2
        assert by_lbl["A"]["survival_pct"] == 50.0
        assert by_lbl["Missing"]["total"] == 1
        assert by_lbl["Missing"]["survival_pct"] == 0.0

    def test_group_denominators_sum_to_total(self, enriched_df: pd.DataFrame) -> None:
        analysis = run_full_analysis(enriched_df)
        assert sum(r["total"] for r in analysis["by_sex"]["groups"]) == 891
        assert sum(r["total"] for r in analysis["by_pclass"]["groups"]) == 891
        assert sum(r["total"] for r in analysis["age"]["by_group"]) == 891
        assert sum(r["total"] for r in analysis["family_size"]["grouped"]) == 891
        assert sum(r["total"] for r in analysis["embarkation"]["groups"]) == 891

    def test_chi_square_and_mannwhitney_degenerate_inputs(self) -> None:
        one_level = pd.DataFrame({"g": ["A", "A"], "survived": [0, 1]})
        assert chi_square_association(one_level, "g")["valid"] is False

        missing_outcome = pd.DataFrame({"fare": [10.0, 20.0], "survived": [1, 1]})
        assert continuous_comparison_by_survival(missing_outcome, "fare")["valid"] is False

    def test_correlation_excludes_duplicate_and_derived_columns(self, enriched_df: pd.DataFrame) -> None:
        corr = compute_non_redundant_correlations(enriched_df)
        excluded = {"alive", "class", "embark_town", "who", "adult_male", "alone", "family_size"}
        assert excluded.isdisjoint(set(corr["variables"]))
        assert corr["pairwise_non_missing_n"]["age"] == 714
        assert corr["pairwise_non_missing_n"]["fare"] == 891


class TestVisualization:
    def test_generate_all_eleven_figures(self, enriched_df: pd.DataFrame, tmp_path: Path) -> None:
        paths = generate_all_figures(enriched_df, out_dir=tmp_path)
        assert len(paths) == 11
        for path in paths:
            assert path.is_file()
            assert path.stat().st_size > 15_000
