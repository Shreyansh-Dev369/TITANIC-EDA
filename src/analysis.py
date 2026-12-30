"""Statistical analysis covering all ten Titanic survival research questions."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.config import AGE_GROUP_ORDER, FAMILY_GROUP_ORDER


def wilson_confidence_interval(survived: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the Wilson score 95% confidence interval for a binomial proportion (in percent)."""
    if total <= 0:
        return (0.0, 0.0)
    if survived < 0 or survived > total:
        raise ValueError(f"Invalid counts: survived={survived}, total={total}.")
    p_hat = survived / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    low = max(0.0, center - half_width) * 100.0
    high = min(1.0, center + half_width) * 100.0
    return (round(low, 2), round(high, 2))


def survival_summary_by_group(
    df: pd.DataFrame,
    group_col: str,
    order: list[Any] | tuple[Any, ...] | None = None,
    include_missing: bool = False,
) -> list[dict[str, Any]]:
    """Compute counts, denominators, survival rates, and Wilson 95% CIs per group."""
    if group_col not in df.columns:
        raise ValueError(f"Column '{group_col}' not found in DataFrame.")
    if "survived" not in df.columns:
        raise ValueError("Column 'survived' not found in DataFrame.")

    working = df.copy()
    if include_missing:
        if isinstance(working[group_col].dtype, pd.CategoricalDtype):
            if "Missing" not in working[group_col].cat.categories:
                working[group_col] = working[group_col].cat.add_categories(["Missing"])
            working[group_col] = working[group_col].fillna("Missing")
        else:
            working[group_col] = working[group_col].astype("object").where(working[group_col].notna(), "Missing")
    else:
        working = working.loc[working[group_col].notna()]

    if working.empty:
        return []

    grouped = (
        working.groupby(group_col, observed=True)["survived"]
        .agg(total="count", survived="sum")
        .reset_index()
    )
    grouped["died"] = grouped["total"] - grouped["survived"]

    if order is not None:
        order_map = {label: idx for idx, label in enumerate(order)}
        grouped["_sort"] = grouped[group_col].map(order_map).fillna(len(order_map))
        grouped = grouped.sort_values("_sort").drop(columns="_sort")

    records: list[dict[str, Any]] = []
    for _, row in grouped.iterrows():
        total = int(row["total"])
        surv = int(row["survived"])
        died = int(row["died"])
        if total == 0:
            continue
        ci_low, ci_high = wilson_confidence_interval(surv, total)
        records.append(
            {
                "group": str(row[group_col]),
                "total": total,
                "survived": surv,
                "died": died,
                "survival_pct": round(100.0 * surv / total, 2),
                "ci_low_pct": ci_low,
                "ci_high_pct": ci_high,
                "small_sample": total < 15,
            }
        )
    return records


def chi_square_association(df: pd.DataFrame, group_col: str, target_col: str = "survived") -> dict[str, Any]:
    """Run Pearson chi-square test of independence and compute Cramér's V effect size."""
    subset = df[[group_col, target_col]].dropna()
    if subset.empty:
        return {"test": "chi_square", "valid": False, "reason": "No non-missing observations."}
    table = pd.crosstab(subset[group_col], subset[target_col])
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"test": "chi_square", "valid": False, "reason": "Fewer than two observed levels."}

    chi2, p_value, dof, expected = stats.chi2_contingency(table)
    n = int(table.to_numpy().sum())
    min_dim = min(table.shape) - 1
    cramers_v = float(math.sqrt(chi2 / (n * min_dim))) if (n > 0 and min_dim > 0) else 0.0
    min_expected = float(expected.min())

    result: dict[str, Any] = {
        "test": "Pearson chi-square",
        "valid": True,
        "n": n,
        "statistic": round(float(chi2), 4),
        "dof": int(dof),
        "p_value": float(p_value),
        "p_display": format_p_value(float(p_value)),
        "cramers_v": round(cramers_v, 4),
        "min_expected_count": round(min_expected, 2),
        "expected_count_warning": min_expected < 5.0,
    }
    if table.shape == (2, 2):
        odds_ratio, fisher_p = stats.fisher_exact(table.to_numpy())
        result["fisher_exact_p"] = float(fisher_p)
        result["fisher_p_display"] = format_p_value(float(fisher_p))
        result["odds_ratio"] = round(float(odds_ratio), 4) if math.isfinite(odds_ratio) else None
    return result


def continuous_comparison_by_survival(df: pd.DataFrame, column: str) -> dict[str, Any]:
    """Compare a continuous feature across survival outcome using non-parametric statistics."""
    subset = df[[column, "survived"]].dropna()
    died_vals = pd.to_numeric(subset.loc[subset["survived"] == 0, column], errors="coerce").dropna()
    surv_vals = pd.to_numeric(subset.loc[subset["survived"] == 1, column], errors="coerce").dropna()
    if died_vals.empty or surv_vals.empty:
        return {"column": column, "valid": False, "reason": "Insufficient observations in one outcome group."}

    u_stat, p_value = stats.mannwhitneyu(surv_vals, died_vals, alternative="two-sided")
    n1 = len(surv_vals)
    n0 = len(died_vals)
    # Rank-biserial correlation: positive values indicate higher values among survivors.
    rank_biserial = float((2.0 * u_stat) / (n1 * n0) - 1.0)

    def _stats_dict(values: pd.Series) -> dict[str, float | int]:
        return {
            "n": int(len(values)),
            "mean": round(float(values.mean()), 2),
            "std": round(float(values.std(ddof=1)), 2) if len(values) > 1 else 0.0,
            "median": round(float(values.median()), 2),
            "q1": round(float(values.quantile(0.25)), 2),
            "q3": round(float(values.quantile(0.75)), 2),
            "iqr": round(float(values.quantile(0.75) - values.quantile(0.25)), 2),
            "min": round(float(values.min()), 2),
            "max": round(float(values.max()), 2),
        }

    return {
        "column": column,
        "valid": True,
        "missing_count": int(df[column].isna().sum()),
        "overall": _stats_dict(pd.concat([died_vals, surv_vals])),
        "survived": _stats_dict(surv_vals),
        "died": _stats_dict(died_vals),
        "test": "Mann-Whitney U (two-sided)",
        "u_statistic": round(float(u_stat), 2),
        "p_value": float(p_value),
        "p_display": format_p_value(float(p_value)),
        "rank_biserial_r": round(rank_biserial, 4),
    }


def format_p_value(p_value: float) -> str:
    """Format p-values cleanly without pretending exact zero."""
    if p_value < 0.0001:
        return "< 0.0001"
    if p_value < 0.001:
        return f"{p_value:.4f}"
    return f"{p_value:.3f}"


def compute_non_redundant_correlations(df: pd.DataFrame) -> dict[str, Any]:
    """Compute Spearman and Pearson correlation matrices on non-duplicate core features."""
    corr_df = pd.DataFrame(
        {
            "survived": pd.to_numeric(df["survived"], errors="coerce"),
            "pclass": pd.to_numeric(df["pclass"], errors="coerce"),
            "female": (df["sex"] == "female").astype(float),
            "age": pd.to_numeric(df["age"], errors="coerce"),
            "sibsp": pd.to_numeric(df["sibsp"], errors="coerce"),
            "parch": pd.to_numeric(df["parch"], errors="coerce"),
            "fare": pd.to_numeric(df["fare"], errors="coerce"),
        }
    )
    labels = ["survived", "pclass", "female", "age", "sibsp", "parch", "fare"]
    spearman = corr_df.corr(method="spearman").round(3)
    pearson = corr_df.corr(method="pearson").round(3)
    pairwise_n = {
        col: int(corr_df[col].notna().sum()) for col in labels
    }
    return {
        "variables": labels,
        "excluded_redundant_variables": [
            "alive (exact mirror of survived)",
            "class (exact mirror of pclass)",
            "embark_town (exact mirror of embarked)",
            "who / adult_male (derived from sex and age)",
            "family_size (exact linear sum sibsp + parch + 1)",
            "alone / is_alone (derived from sibsp + parch == 0)",
        ],
        "pairwise_non_missing_n": pairwise_n,
        "spearman": {r: {c: float(spearman.loc[r, c]) for c in labels} for r in labels},
        "pearson": {r: {c: float(pearson.loc[r, c]) for c in labels} for r in labels},
    }


def compute_embarkation_class_mix(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Quantify passenger-class composition within each embarkation port (confounding check)."""
    subset = df.loc[df["embarked_label"] != "Missing"]
    ct = pd.crosstab(subset["embarked_label"], subset["pclass_label"])
    rows: list[dict[str, Any]] = []
    for port in ("Cherbourg (C)", "Queenstown (Q)", "Southampton (S)"):
        if port not in ct.index:
            continue
        total = int(ct.loc[port].sum())
        entry: dict[str, Any] = {"port": port, "total": total}
        for cls in ("1st Class", "2nd Class", "3rd Class"):
            cnt = int(ct.loc[port, cls]) if cls in ct.columns else 0
            key = cls.lower().replace(" ", "_")
            entry[f"{key}_count"] = cnt
            entry[f"{key}_pct"] = round(100.0 * cnt / total, 2) if total else 0.0
        rows.append(entry)
    return rows


def compute_age_sex_matrix(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute survival counts and rates cross-tabulated by life-stage group and sex."""
    rows: list[dict[str, Any]] = []
    for age_grp in AGE_GROUP_ORDER:
        for sex_val in ("Female", "Male"):
            sub = df.loc[(df["age_group"] == age_grp) & (df["sex_label"] == sex_val)]
            total = int(len(sub))
            surv = int(sub["survived"].sum()) if total else 0
            ci_low, ci_high = wilson_confidence_interval(surv, total) if total else (0.0, 0.0)
            rows.append(
                {
                    "age_group": age_grp,
                    "sex": sex_val,
                    "total": total,
                    "survived": surv,
                    "died": total - surv,
                    "survival_pct": round(100.0 * surv / total, 2) if total else 0.0,
                    "ci_low_pct": ci_low,
                    "ci_high_pct": ci_high,
                    "small_sample": total < 15,
                }
            )
    return rows


def compute_pclass_sex_matrix(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compute survival counts and rates cross-tabulated by passenger class and sex."""
    rows: list[dict[str, Any]] = []
    for cls in ("1st Class", "2nd Class", "3rd Class"):
        for sex_val in ("Female", "Male"):
            sub = df.loc[(df["pclass_label"] == cls) & (df["sex_label"] == sex_val)]
            total = int(len(sub))
            surv = int(sub["survived"].sum()) if total else 0
            ci_low, ci_high = wilson_confidence_interval(surv, total) if total else (0.0, 0.0)
            rows.append(
                {
                    "pclass": cls,
                    "sex": sex_val,
                    "total": total,
                    "survived": surv,
                    "died": total - surv,
                    "survival_pct": round(100.0 * surv / total, 2) if total else 0.0,
                    "ci_low_pct": ci_low,
                    "ci_high_pct": ci_high,
                    "small_sample": total < 15,
                }
            )
    return rows


def run_full_analysis(enriched_df: pd.DataFrame) -> dict[str, Any]:
    """Execute all ten research-question analyses and statistical checks."""
    total = int(len(enriched_df))
    survived = int(enriched_df["survived"].sum())
    died = total - survived
    ci_low, ci_high = wilson_confidence_interval(survived, total)

    zero_fare_df = enriched_df.loc[enriched_df["fare"] == 0]
    age_missing_survival = survival_summary_by_group(
        enriched_df.assign(
            age_status=np.where(enriched_df["age"].isna(), "Missing age", "Recorded age")
        ),
        "age_status",
        order=("Recorded age", "Missing age"),
    )
    deck_presence_survival = survival_summary_by_group(
        enriched_df.assign(
            deck_status=np.where(
                enriched_df["has_deck_record"], "Deck recorded", "Deck missing"
            )
        ),
        "deck_status",
        order=("Deck recorded", "Deck missing"),
    )

    # Known-age chi-square excludes "Missing age" so missingness is tested separately.
    known_age_df = enriched_df.loc[enriched_df["age"].notna()].copy()
    known_age_df["age_group"] = known_age_df["age_group"].cat.remove_unused_categories()

    embark_known_df = enriched_df.loc[enriched_df["embarked"].notna()].copy()

    return {
        "overall": {
            "total": total,
            "survived": survived,
            "died": died,
            "survival_pct": round(100.0 * survived / total, 2),
            "non_survival_pct": round(100.0 * died / total, 2),
            "ci_low_pct": ci_low,
            "ci_high_pct": ci_high,
        },
        "by_sex": {
            "groups": survival_summary_by_group(enriched_df, "sex_label", order=("Female", "Male")),
            "test": chi_square_association(enriched_df, "sex_label"),
        },
        "by_pclass": {
            "groups": survival_summary_by_group(
                enriched_df, "pclass_label", order=("1st Class", "2nd Class", "3rd Class")
            ),
            "test": chi_square_association(enriched_df, "pclass_label"),
        },
        "by_pclass_and_sex": compute_pclass_sex_matrix(enriched_df),
        "age": {
            "comparison": continuous_comparison_by_survival(enriched_df, "age"),
            "by_group": survival_summary_by_group(
                enriched_df, "age_group", order=AGE_GROUP_ORDER
            ),
            "known_age_group_test": chi_square_association(known_age_df, "age_group"),
            "missingness_survival": age_missing_survival,
            "missingness_test": chi_square_association(
                enriched_df.assign(
                    age_status=np.where(enriched_df["age"].isna(), "Missing age", "Recorded age")
                ),
                "age_status",
            ),
        },
        "fare": {
            "comparison": continuous_comparison_by_survival(enriched_df, "fare"),
            "by_band": survival_summary_by_group(
                enriched_df,
                "fare_band",
                order=("£0 (Zero fare)", ">£0–£10", ">£10–£30", ">£30–£80", ">£80"),
            ),
            "zero_fare_count": int(len(zero_fare_df)),
            "zero_fare_survived": int(zero_fare_df["survived"].sum()) if not zero_fare_df.empty else 0,
            "zero_fare_by_class": zero_fare_df["pclass_label"].value_counts().to_dict(),
        },
        "family_size": {
            "exact": survival_summary_by_group(enriched_df, "family_size"),
            "grouped": survival_summary_by_group(
                enriched_df, "family_group", order=FAMILY_GROUP_ORDER
            ),
            "test": chi_square_association(enriched_df, "family_group"),
        },
        "travel_alone": {
            "groups": survival_summary_by_group(
                enriched_df, "travel_status", order=("With family", "Travelling alone")
            ),
            "test": chi_square_association(enriched_df, "travel_status"),
        },
        "embarkation": {
            "groups": survival_summary_by_group(
                enriched_df,
                "embarked_label",
                order=("Cherbourg (C)", "Queenstown (Q)", "Southampton (S)", "Missing"),
            ),
            "known_port_test": chi_square_association(embark_known_df, "embarked_label"),
            "class_mix": compute_embarkation_class_mix(enriched_df),
            "missing_embarked_count": int(enriched_df["embarked"].isna().sum()),
            "missing_embarked_survived": int(
                enriched_df.loc[enriched_df["embarked"].isna(), "survived"].sum()
            ),
        },
        "age_sex_interaction": compute_age_sex_matrix(enriched_df),
        "deck_missingness_survival": {
            "groups": deck_presence_survival,
            "test": chi_square_association(
                enriched_df.assign(
                    deck_status=np.where(
                        enriched_df["has_deck_record"], "Deck recorded", "Deck missing"
                    )
                ),
                "deck_status",
            ),
        },
        "correlations": compute_non_redundant_correlations(enriched_df),
    }
