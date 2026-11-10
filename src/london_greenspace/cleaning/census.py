"""Utilities for cleaning 2021 Census data at LSOA level."""

import csv
from pathlib import Path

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

def find_nomis_header(path: str | Path) -> int:
    """Find the row containing the Nomis LSOA column headings."""
    with open(path, encoding="utf-8-sig", newline="") as file:
        for row_number, row in enumerate(csv.reader(file)):
            if row and row[0].strip() == "2021 super output area - lower layer":
                return row_number

    raise ValueError(f"Could not find a Nomis LSOA header in {path}")


def load_nomis_csv(path: str | Path) -> pd.DataFrame:
    """Load a Nomis Census CSV and validate its LSOA identifiers."""
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(f"Census file not found: {path}")

    header_row = find_nomis_header(path)
    df = pd.read_csv(path, skiprows=header_row, encoding="utf-8-sig")

    geography_column = "2021 super output area - lower layer"

    df["LSOA_Code"] = extract_lsoa_codes(df[geography_column])

    # Remove trailing Nomis notes, but reject malformed geography rows
    # rather than silently excluding them.
    valid = df["LSOA_Code"].notna()
    invalid_rows = df.loc[~valid]

    if not invalid_rows.empty:
        print(f"{path.name}: excluded {len(invalid_rows)} non-LSOA rows")

    df = df.loc[valid].copy()

    validate_lsoa_codes(df)

    return df.reset_index(drop=True)

def reconcile_merton(
    london_df: pd.DataFrame,
    merton_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add missing Merton LSOAs without duplicating existing records."""
    validate_lsoa_codes(london_df)
    validate_lsoa_codes(merton_df)

    london_codes = set(london_df["LSOA_Code"])
    missing = merton_df.loc[
        ~merton_df["LSOA_Code"].isin(london_codes)
    ].copy()

    # Both inputs must have matching columns before concatenation.
    if set(london_df.columns) != set(merton_df.columns):
        raise ValueError(
            "London and Merton datasets have different columns. "
            "Standardise their schemas before reconciliation."
        )

    combined = pd.concat(
        [london_df, missing],
        ignore_index=True,
    )

    validate_lsoa_codes(combined)

    return combined

def reconcile_partial_merton(
    london_df: pd.DataFrame,
    merton_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add Merton LSOAs while preserving London-only columns."""
    validate_lsoa_codes(london_df)
    validate_lsoa_codes(merton_df)

    missing_columns = set(merton_df.columns) - set(london_df.columns)

    if missing_columns:
        raise ValueError(
            f"Unexpected Merton columns: {sorted(missing_columns)}"
        )

    new_rows = merton_df.loc[
        ~merton_df["LSOA_Code"].isin(london_df["LSOA_Code"])
    ].copy()

    # Columns unavailable in Merton become missing values, not zeros.
    new_rows = new_rows.reindex(columns=london_df.columns)

    combined = pd.concat([london_df, new_rows], ignore_index=True)

    validate_lsoa_codes(combined)

    return combined

def exclude_city_of_london(df: pd.DataFrame) -> pd.DataFrame:
    """Exclude City of London LSOAs using Census geography labels."""
    geography_column = "2021 super output area - lower layer"

    if geography_column not in df.columns:
        raise ValueError(f"Missing geography column: {geography_column}")

    city_rows = df[geography_column].str.contains(
        r":\s*City of London\s",
        case=False,
        na=False,
        regex=True,
    )

    return df.loc[~city_rows].copy()