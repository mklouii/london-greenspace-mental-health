import pandas as pd

LOOKUP_COLUMNS = {
    "LSOA21CD": "LSOA_Code",
    "LSOA21NM": "LSOA_Name",
    "LAD22CD": "LAD_Code",
    "LAD22NM": "LAD_Name",
}


def clean_lsoa_lookup(df: pd.DataFrame) -> pd.DataFrame:
    """Create a unique London 2021 LSOA-to-LAD lookup."""
    missing_columns = set(LOOKUP_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing lookup columns: {sorted(missing_columns)}")

    london = df.loc[
        df["LAD22CD"].str.startswith("E09", na=False),
        list(LOOKUP_COLUMNS),
    ].copy()

    london = london.rename(columns=LOOKUP_COLUMNS)

    if london.isna().any().any():
        raise ValueError("London lookup contains missing geographic identifiers.")

    conflicting = (
        london.groupby("LSOA_Code")[["LSOA_Name", "LAD_Code", "LAD_Name"]]
        .nunique()
        .gt(1)
        .any(axis=1)
    )

    if conflicting.any():
        raise ValueError(
            f"Conflicting mappings for {conflicting.sum()} LSOAs."
        )

    london = london.drop_duplicates(subset="LSOA_Code")

    return london.sort_values("LSOA_Code").reset_index(drop=True)