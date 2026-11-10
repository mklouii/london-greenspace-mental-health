from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/census_2021.csv")


def main():
    """Check geographic coverage, duplicates and missing data."""
    df = pd.read_csv(DATA_PATH)

    print(f"Rows: {len(df):,}")
    print(f"Columns: {len(df.columns)}")

    print(f"\nDuplicate LSOAs: {df['LSOA_Code'].duplicated().sum()}")
    print(f"Missing LSOA codes: {df['LSOA_Code'].isna().sum()}")

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    print("\nColumns containing missing values:")
    for column, count in missing.items():
        print(f"  {column}: {count:,}")

    print(f"\nTotal missing values: {missing.sum():,}")

    assert len(df) == 4988
    assert df["LSOA_Code"].is_unique
    assert df["LSOA_Code"].notna().all()
    assert missing.sum() == 3276


if __name__ == "__main__":
    main()