from pathlib import Path

from london_greenspace.cleaning.census import (
    exclude_city_of_london,
    load_nomis_csv,
    reconcile_merton,
    reconcile_partial_merton,
    validate_lsoa_codes,
)

RAW = Path("data/raw/census")
OUTPUT = Path("data/processed/census_2021.csv")

DATASETS = {
    "age": ("Age 2021.csv", "Merton_Age.csv", False),
    "education": ("Education 2021.csv", "Merton_Quals.csv", False),
    "ethnicity": ("Ethnic Group 2021.csv", "Merton_Eth.csv", True),
    "occupation": ("Occupation 2021.csv", "Merton_Occ.csv", False),
    "property": ("Property Type.csv", "Merton_Property.csv", False),
    "tenure": ("Tenure 2021.csv", "Merton_Tenure.csv", True),
}


def prepare_dataset(name, london_file, merton_file, partial):
    """Load, reconcile, filter and prefix one Census dataset."""
    london = load_nomis_csv(RAW / london_file)
    merton = load_nomis_csv(RAW / "merton" / merton_file)

    reconcile = reconcile_partial_merton if partial else reconcile_merton
    combined = reconcile(london, merton)
    combined = exclude_city_of_london(combined)

    geography = "2021 super output area - lower layer"
    combined = combined.drop(columns=[geography])

    # Prefix variables to avoid collisions such as "Total".
    combined = combined.rename(
        columns={
            col: f"{name}_{col}"
            for col in combined.columns
            if col != "LSOA_Code"
        }
    )

    validate_lsoa_codes(combined)
    print(f"{name}: {len(combined):,} LSOAs")

    return combined


def main():
    """Merge the six Census tables into one LSOA-level dataset."""
    tables = {
        name: prepare_dataset(name, *settings)
        for name, settings in DATASETS.items()
    }

    merged = tables["age"]

    for name, table in tables.items():
        if name == "age":
            continue

        merged = merged.merge(
            table,
            on="LSOA_Code",
            how="left",
            validate="one_to_one",
        )

    validate_lsoa_codes(merged)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUTPUT, index=False)

    print(f"\nFinal dataset: {len(merged):,} rows")
    print(f"Columns: {len(merged.columns)}")
    print(f"Missing values: {merged.isna().sum().sum():,}")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()