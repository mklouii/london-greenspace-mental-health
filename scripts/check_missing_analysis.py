"""Inspect missing patterns in the combined analysis table."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data" / "processed" / "analysis_table_2021.csv"
)


def main() -> None:
    data = pd.read_csv(INPUT_PATH)

    target_missing = data["SAMHI_2021"].isna()

    print("DEPRIVATION MISSINGNESS MATCHES TARGET MISSINGNESS")
    for column in [
        "IMD_Score",
        "Income_Deprivation",
        "Crime_Deprivation",
    ]:
        matches = data[column].isna().eq(target_missing).all()
        print(f"{column}: {matches}")

    census_prefixes = (
        "age_",
        "education_",
        "ethnicity_",
        "occupation_",
        "property_",
        "tenure_",
    )

    census_columns = [
        column
        for column in data.columns
        if column.startswith(census_prefixes)
    ]

    missing_columns = [
        column
        for column in census_columns
        if data[column].isna().any()
    ]

    print(f"\nCensus columns with missing values: {len(missing_columns)}")

    if not missing_columns:
        return

    missing_masks = data[missing_columns].isna()
    affected = missing_masks.any(axis=1)

    same_rows = missing_masks.eq(
        missing_masks.iloc[:, 0],
        axis="index",
    ).all().all()

    print(f"Same rows missing across these columns: {same_rows}")
    print(f"Neighbourhoods affected: {affected.sum():,}")
    print(
        "Affected neighbourhoods with observed SAMHI: "
        f"{(affected & ~target_missing).sum():,}"
    )

    print("\nAFFECTED NEIGHBOURHOODS BY BOROUGH")
    print(
        data.loc[affected]
        .groupby("LAD_Name")
        .size()
        .sort_values(ascending=False)
        .to_string()
    )

    print("\nBOUNDARY CATEGORIES AMONG AFFECTED NEIGHBOURHOODS")
    print(
        data.loc[affected, "CHGIND"]
        .value_counts()
        .to_string()
    )

    print("\nFIRST 10 AFFECTED NEIGHBOURHOODS")
    print(
        data.loc[
            affected,
            ["LSOA_Code", "LSOA_Name", "LAD_Name", "CHGIND"],
        ]
        .head(10)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()