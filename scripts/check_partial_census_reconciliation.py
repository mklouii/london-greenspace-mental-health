from pathlib import Path

from london_greenspace.cleaning.census import (
    load_nomis_csv,
    reconcile_partial_merton,
)

census_dir = Path("data/raw/census")

datasets = {
    "Ethnicity": ("Ethnic Group 2021.csv", "Merton_Eth.csv"),
    "Tenure": ("Tenure 2021.csv", "Merton_Tenure.csv"),
}

for name, (london_file, merton_file) in datasets.items():
    london = load_nomis_csv(census_dir / london_file)
    merton = load_nomis_csv(census_dir / "merton" / merton_file)

    combined = reconcile_partial_merton(london, merton)

    london_only_columns = sorted(
        set(london.columns) - set(merton.columns)
    )

    new_rows = combined.loc[
        ~combined["LSOA_Code"].isin(london["LSOA_Code"])
    ]

    print(f"\n{name}")
    print(f"  London LSOAs: {len(london):,}")
    print(f"  Merton LSOAs: {len(merton):,}")
    print(f"  Combined LSOAs: {len(combined):,}")
    print(f"  New LSOAs added: {len(new_rows):,}")
    print(f"  London-only columns: {len(london_only_columns)}")

    for column in london_only_columns:
        assert new_rows[column].isna().all()

    assert combined["LSOA_Code"].is_unique