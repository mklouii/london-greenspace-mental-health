from pathlib import Path

from london_greenspace.cleaning.census import load_nomis_csv

census_dir = Path("data/raw/census")

files = [
    "Age 2021.csv",
    "Education 2021.csv",
    "Ethnic Group 2021.csv",
    "Occupation 2021.csv",
    "Property Type.csv",
    "Tenure 2021.csv",
]

for filename in files:
    df = load_nomis_csv(census_dir / filename)

    print(f"\n{filename}")
    print(f"LSOAs: {len(df):,}")
    print(f"Columns: {len(df.columns)}")
    print(f"Unique LSOAs: {df['LSOA_Code'].nunique():,}")