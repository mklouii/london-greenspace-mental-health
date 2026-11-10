import pandas as pd


def clean_samhi(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the 2021 SAMHI measures at 2011 LSOA geography."""
    columns = {
        "lsoa11": "LSOA11_Code",
        "samhi_index.2021": "SAMHI_2021",
        "samhi_dec.2021": "SAMHI_Decile_2021",
    }

    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing SAMHI columns: {sorted(missing)}")

    result = df[list(columns)].rename(columns=columns).copy()

    if result["LSOA11_Code"].isna().any():
        raise ValueError("SAMHI contains missing LSOA codes.")

    if result["LSOA11_Code"].duplicated().any():
        raise ValueError("SAMHI contains duplicate LSOA codes.")

    result["SAMHI_2021"] = pd.to_numeric(
        result["SAMHI_2021"], errors="raise"
    )
    result["SAMHI_Decile_2021"] = pd.to_numeric(
        result["SAMHI_Decile_2021"], errors="raise"
    )

    if result[["SAMHI_2021", "SAMHI_Decile_2021"]].isna().any().any():
        raise ValueError("SAMHI contains missing outcome values.")

    if not result["SAMHI_Decile_2021"].isin(range(1, 11)).all():
        raise ValueError("SAMHI deciles must be between 1 and 10.")

    return result.sort_values("LSOA11_Code").reset_index(drop=True)