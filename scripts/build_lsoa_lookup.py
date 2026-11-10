from pathlib import Path

import pandas as pd

from london_greenspace.cleaning.lookups import clean_lsoa_lookup

RAW_PATH = Path("data/raw/lookups/LSOA to LAD Lookup.csv")
CENSUS_PATH = Path("data/processed/census_2021.csv")
OUTPUT_PATH = Path("data/processed/lsoa_lookup_2021.csv")


def main():
    raw_lookup = pd.read_csv(RAW_PATH)
    census = pd.read_csv(CENSUS_PATH)

    lookup = clean_lsoa_lookup(raw_lookup)

    # Keep the same study area as our Census dataset.
    lookup = lookup.loc[lookup["LAD_Name"] != "City of London"].copy()

    census_codes = set(census["LSOA_Code"])
    lookup_codes = set(lookup["LSOA_Code"])

    missing = sorted(census_codes - lookup_codes)
    extra = sorted(lookup_codes - census_codes)

    print(f"Cleaned lookup rows: {len(lookup):,}")
    print(f"Census LSOAs missing from lookup: {len(missing)}")
    print(f"Lookup LSOAs missing from Census: {len(extra)}")

    if missing or extra:
        print(f"First 10 missing: {missing[:10]}")
        print(f"First 10 extra: {extra[:10]}")
        raise ValueError("Lookup and Census geographic coverage do not match.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lookup.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved cleaned lookup to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()