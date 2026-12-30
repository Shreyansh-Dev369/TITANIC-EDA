"""Reproducible feature engineering without target leakage or silent imputation."""

from __future__ import annotations

import pandas as pd

from src.config import AGE_GROUP_ORDER, EMBARK_PORT_LABELS, FAMILY_GROUP_ORDER


def assign_age_group(age: float | int | None) -> str:
    """Assign an explicit life-stage category while preserving missing ages."""
    if pd.isna(age):
        return "Missing age"
    value = float(age)
    if value < 0:
        raise ValueError(f"Age cannot be negative: {value}")
    if value <= 12:
        return "Child (0–12)"
    if value <= 17:
        return "Teen (13–17)"
    if value <= 35:
        return "Young Adult (18–35)"
    if value <= 59:
        return "Middle Adult (36–59)"
    return "Older Adult (60+)"


def assign_family_group(family_size: int) -> str:
    """Bucket total party size (self + siblings/spouses + parents/children)."""
    if family_size < 1:
        raise ValueError(f"Family size must be at least 1, got {family_size}.")
    if family_size == 1:
        return "Solo (1)"
    if family_size <= 4:
        return "Small (2–4)"
    return "Large (5+)"


def assign_fare_band(fare: float | int | None) -> str:
    """Assign interpretable GBP fare bands without using the survival outcome."""
    if pd.isna(fare):
        return "Missing fare"
    value = float(fare)
    if value < 0:
        raise ValueError(f"Fare cannot be negative: {value}")
    if value == 0:
        return "£0 (Zero fare)"
    if value <= 10:
        return ">£0–£10"
    if value <= 30:
        return ">£10–£30"
    if value <= 80:
        return ">£30–£80"
    return ">£80"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a new enriched DataFrame with reproducible derived columns."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    required = {"pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Cannot engineer features; missing columns: {', '.join(missing)}.")

    enriched = df.copy()
    enriched["family_size"] = enriched["sibsp"].astype(int) + enriched["parch"].astype(int) + 1
    enriched["is_alone"] = enriched["family_size"] == 1
    enriched["travel_status"] = enriched["is_alone"].map({True: "Travelling alone", False: "With family"})
    enriched["family_group"] = pd.Categorical(
        enriched["family_size"].map(assign_family_group),
        categories=list(FAMILY_GROUP_ORDER),
        ordered=True,
    )
    enriched["age_group"] = pd.Categorical(
        enriched["age"].map(assign_age_group),
        categories=list(AGE_GROUP_ORDER),
        ordered=True,
    )
    enriched["age_missing"] = enriched["age"].isna()
    enriched["fare_band"] = pd.Categorical(
        enriched["fare"].map(assign_fare_band),
        categories=["£0 (Zero fare)", ">£0–£10", ">£10–£30", ">£30–£80", ">£80", "Missing fare"],
        ordered=True,
    )
    enriched["embarked_label"] = enriched["embarked"].map(EMBARK_PORT_LABELS).fillna("Missing")
    enriched["pclass_label"] = enriched["pclass"].map(
        {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
    )
    enriched["sex_label"] = enriched["sex"].map({"female": "Female", "male": "Male"}).fillna("Missing")
    enriched["sex_binary_female"] = (enriched["sex"] == "female").astype(int)
    enriched["has_deck_record"] = (
        enriched["deck"].notna() if "deck" in enriched.columns else False
    )
    return enriched
