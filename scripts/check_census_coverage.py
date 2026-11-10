from pathlib import Path

from london_greenspace.cleaning.census import (
    load_nomis_csv,
    reconcile_merton,
)

census_dir = Path("data/raw/census")

age = reconcile_merton(
    load_nomis_csv(census_dir / "Age 2021.csv"),
    load_nomis_csv(census_dir / "merton" / "Merton_Age.csv"),
)

property_type = load_nomis_csv(census_dir / "Property Type.csv")

missing_codes = sorted(
    set(age["LSOA_Code"]) - set(property_type["LSOA_Code"])
)

print(f"Age LSOAs: {len(age):,}")
print(f"Property Type LSOAs: {len(property_type):,}")
print(f"Missing Property Type LSOAs: {len(missing_codes)}")

print("\nMissing codes and geography labels:")

for code in missing_codes:
    row = age.loc[age["LSOA_Code"] == code]

    geography = row[
        "2021 super output area - lower layer"
    ].iloc[0]

    print(f"{code}: {geography}")