import csv
from pathlib import Path

from london_greenspace.cleaning.census import load_nomis_csv

census_dir = Path("data/raw/census")
merton_dir = census_dir / "merton"

datasets = {
    "Age": ("Age 2021.csv", "Merton_Age.csv"),
    "Education": ("Education 2021.csv", "Merton_Quals.csv"),
    "Ethnicity": ("Ethnic Group 2021.csv", "Merton_Eth.csv"),
    "Occupation": ("Occupation 2021.csv", "Merton_Occ.csv"),
    "Property": ("Property Type.csv", "Merton_Property.csv"),
    "Tenure": ("Tenure 2021.csv", "Merton_Tenure.csv"),
}

for name, (london_file, merton_file) in datasets.items():
    print(f"\n{'=' * 60}")
    print(name.upper())
    print("=" * 60)

    london = load_nomis_csv(census_dir / london_file)

    print("\nLondon columns:")
    for column in london.columns:
        print(f"  {column}")

    merton_path = merton_dir / merton_file

    print("\nMerton first 12 rows:")

    with open(merton_path, encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)

        for row_number, row in enumerate(reader):
            if row_number >= 12:
                break

            print(f"  Row {row_number + 1}: {row}")