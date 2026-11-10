import pandas as pd

IMD_COLUMNS = {
    "LSOA code (2011)": "LSOA11_Code",
    "Index of Multiple Deprivation (IMD) Score": "IMD_Score",
    "Income Score (rate)": "Income_Deprivation",
    "Crime Score": "Crime_Deprivation",
}


def clean_deprivation(df: pd.DataFrame) -> pd.DataFrame:
    """Clean selected 2019 deprivation measures at 2011 LSOA level."""
    missing = set(IMD_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing IMD columns: {sorted(missing)}")

    result = df[list(IMD_COLUMNS)].rename(columns=IMD_COLUMNS).copy()

    if result["LSOA11_Code"].isna().any():
        raise ValueError("Missing 2011 LSOA codes.")

    if result["LSOA11_Code"].duplicated().any():
        raise ValueError("Duplicate 2011 LSOA codes.")

    numeric_columns = [
        "IMD_Score",
        "Income_Deprivation",
        "Crime_Deprivation",
    ]

    for column in numeric_columns:
        result[column] = pd.to_numeric(result[column], errors="raise")

    if result[numeric_columns].isna().any().any():
        raise ValueError("Missing deprivation scores.")

    return result.sort_values("LSOA11_Code").reset_index(drop=True)