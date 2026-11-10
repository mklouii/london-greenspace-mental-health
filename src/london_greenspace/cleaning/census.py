"""Utilities for cleaning 2021 Census data at LSOA level."""

import pandas as pd

LSOA_PATTERN = r"\b(E01\d{6})\b"


def extract_lsoa_codes(values: pd.Series) -> pd.Series:
    """Extract 2021 English LSOA codes from Census geography labels."""
    return values.astype("string").str.extract(
        LSOA_PATTERN, expand=False
    )


def validate_lsoa_codes(df: pd.DataFrame) -> None:
    """Raise an error for missing or duplicated LSOA codes."""
    if "LSOA_Code" not in df.columns:
        raise ValueError("Missing required column: LSOA_Code")

    if df["LSOA_Code"].isna().any():
        raise ValueError("Dataset contains missing LSOA codes")

    if df["LSOA_Code"].duplicated().any():
        raise ValueError("Dataset contains duplicate LSOA codes")