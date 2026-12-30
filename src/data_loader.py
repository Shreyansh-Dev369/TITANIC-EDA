"""Dataset loading and integrity verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from src.config import DATASET_SHA256, RAW_DATASET_PATH, REQUIRED_COLUMNS, ROOT_DIR


def compute_sha256(path: Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_dataset_integrity(
    path: Path = RAW_DATASET_PATH,
    expected_sha256: str = DATASET_SHA256,
) -> dict[str, object]:
    """Check that the raw CSV file exists and matches the expected SHA-256 digest."""
    file_path = Path(path)
    actual_sha256 = compute_sha256(file_path)
    size_bytes = file_path.stat().st_size
    try:
        rel_path = file_path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        rel_path = file_path.name
    return {
        "path": rel_path,
        "size_bytes": size_bytes,
        "sha256": actual_sha256,
        "expected_sha256": expected_sha256.lower(),
        "matches_expected": actual_sha256 == expected_sha256.lower(),
    }


def validate_schema(
    df: pd.DataFrame,
    required_columns: tuple[str, ...] = REQUIRED_COLUMNS,
) -> None:
    """Validate that a DataFrame is non-empty and contains required columns and valid ranges."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Dataset DataFrame is empty (0 rows).")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")

    survived_values = set(df["survived"].dropna().unique())
    if not survived_values.issubset({0, 1}):
        raise ValueError(
            f"Column 'survived' must contain only 0 and 1, found: {sorted(survived_values)}."
        )

    pclass_values = set(df["pclass"].dropna().unique())
    if not pclass_values.issubset({1, 2, 3}):
        raise ValueError(
            f"Column 'pclass' must contain only 1, 2, and 3, found: {sorted(pclass_values)}."
        )

    numeric_age = pd.to_numeric(df["age"], errors="coerce")
    if (df["age"].notna() & numeric_age.isna()).any():
        raise ValueError("Column 'age' contains non-numeric values.")
    if (numeric_age.dropna() < 0).any():
        raise ValueError("Column 'age' contains negative values.")

    numeric_fare = pd.to_numeric(df["fare"], errors="coerce")
    if (df["fare"].notna() & numeric_fare.isna()).any():
        raise ValueError("Column 'fare' contains non-numeric values.")
    if (numeric_fare.dropna() < 0).any():
        raise ValueError("Column 'fare' contains negative values.")


def load_titanic_data(
    path: Path = RAW_DATASET_PATH,
    verify_checksum: bool = False,
) -> pd.DataFrame:
    """Load and validate the raw Titanic CSV without altering its source file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    if verify_checksum:
        check = verify_dataset_integrity(file_path)
        if not check["matches_expected"]:
            raise ValueError(
                f"Checksum mismatch for {file_path}: "
                f"expected {check['expected_sha256']}, got {check['sha256']}."
            )

    try:
        df = pd.read_csv(file_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: {file_path}") from exc

    validate_schema(df)
    return df
