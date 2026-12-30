"""Central configuration, filesystem paths, and visual tokens."""

from __future__ import annotations

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RAW_DATASET_PATH = DATA_RAW_DIR / "titanic.csv"
ENRICHED_DATASET_PATH = DATA_PROCESSED_DIR / "titanic_enriched.csv"
SUMMARY_JSON_PATH = DATA_PROCESSED_DIR / "summary.json"

REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
SITE_DIR = REPORTS_DIR / "site"
SITE_IMAGES_DIR = SITE_DIR / "assets" / "images"
SITE_FIGURES_DIR = SITE_IMAGES_DIR / "figures"
HERO_PHOTO_PATH = SITE_IMAGES_DIR / "rms-titanic-southampton-1912.jpg"

DATASET_SOURCE_PAGE = "https://github.com/mwaskom/seaborn-data/blob/master/titanic.csv"
DATASET_RAW_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
DATASET_SHA256 = "81787d320d7f7b03df935e91de8bd19e11d45c5bbcab86ef4d4a76dc91b7d4f2"
DATASET_RETRIEVED_DATE = "2026-12-31"

REQUIRED_COLUMNS: tuple[str, ...] = (
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
)

EXPECTED_RAW_COLUMNS: tuple[str, ...] = (
    "survived",
    "pclass",
    "sex",
    "age",
    "sibsp",
    "parch",
    "fare",
    "embarked",
    "class",
    "who",
    "adult_male",
    "deck",
    "embark_town",
    "alive",
    "alone",
)

# Columns that duplicate or deterministically encode other columns in seaborn's titanic.csv.
REDUNDANT_COLUMN_MAP: dict[str, str] = {
    "class": "Text mirror of ordinal integer `pclass` (1=First, 2=Second, 3=Third).",
    "alive": "Text mirror of binary target `survived` (0=no, 1=yes).",
    "embark_town": "Full port name mirroring `embarked` (C=Cherbourg, Q=Queenstown, S=Southampton).",
    "who": "Deterministic grouping derived from `sex` and `age` (< 16 classified as child).",
    "adult_male": "Deterministic flag derived from `sex == 'male'` and `age >= 16`.",
    "alone": "Deterministic flag equal to `(sibsp + parch) == 0`.",
}

# Editorial maritime-research visual palette (synchronized with reports/site/assets/css/styles.css).
PALETTE = {
    "navy": "#102033",
    "navy_mid": "#1F4B66",
    "teal_soft": "#4A7B91",
    "ivory": "#F6F2E9",
    "ivory_deep": "#ECE6D8",
    "grid": "#D8D0C1",
    "crimson": "#8F2D32",
    "crimson_soft": "#B55A5E",
    "ochre": "#A67C37",
    "charcoal": "#22262A",
    "muted": "#565D64",
    "white": "#FFFFFF",
}

AGE_GROUP_ORDER: tuple[str, ...] = (
    "Child (0–12)",
    "Teen (13–17)",
    "Young Adult (18–35)",
    "Middle Adult (36–59)",
    "Older Adult (60+)",
    "Missing age",
)

FAMILY_GROUP_ORDER: tuple[str, ...] = (
    "Solo (1)",
    "Small (2–4)",
    "Large (5+)",
)

EMBARK_PORT_LABELS: dict[str, str] = {
    "C": "Cherbourg (C)",
    "Q": "Queenstown (Q)",
    "S": "Southampton (S)",
}

HERO_IMAGE_CREDIT = {
    "title": "RMS Titanic departing Southampton on April 10, 1912",
    "photographer": "Francis Godolphin Osbourne Stuart (1843–1923)",
    "date": "10 April 1912",
    "license": "Public domain (PD-old-100-expired)",
    "source_url": "https://commons.wikimedia.org/wiki/File:RMS_Titanic_3.jpg",
    "local_path": "assets/images/rms-titanic-southampton-1912.jpg",
}
