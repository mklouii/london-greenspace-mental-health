from pathlib import Path

from london_greenspace.cleaning.census import (
    load_nomis_csv,
    reconcile_merton,
)

census_dir = Path("data/raw/census")

datasets = {
    "Age": ("Age 2021.csv", "Merton_Age.csv"),
    "Education": ("Education 2021.csv", "Merton_Quals.csv"),
    "Occupation": ("Occupation 2021.csv", "Merton_Occ.csv"),
    "Property": ("Property Type.csv", "Merton_Property.csv"),
}

for name, (london_file, merton_file) in datasets.items():
    london = load_nomis_csv(census_dir / london_file)
    merton = load_nomis_csv(census_dir / "merton" / merton_file)

    combined = reconcile_merton(london, merton)

    added = len(combined) - len(london)

    print(f"\n{name}")
    print(f"  London LSOAs: {len(london):,}")
    print(f"  Merton LSOAs: {len(merton):,}")
    print(f"  New LSOAs added: {added:,}")
    print(f"  Combined LSOAs: {len(combined):,}")
    print(f"  Unique LSOAs: {combined['LSOA_Code'].nunique():,}")

# Compare Property Type coverage with the reconciled Age dataset.
age_london = load_nomis_csv(census_dir / "Age 2021.csv")
age_merton = load_nomis_csv(census_dir / "merton" / "Merton_Age.csv")
age_combined = reconcile_merton(age_london, age_merton)

property_df = load_nomis_csv(census_dir / "Property Type.csv")

missing_property_codes = sorted(
    set(age_combined["LSOA_Code"]) - set(property_df["LSOA_Code"])
)

print("\nLSOAs missing from Property Type:")
for code in missing_property_codes:
    print(f"  {code}")

print(f"Total missing: {len(missing_property_codes)}")