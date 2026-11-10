import pandas as pd

from london_greenspace.cleaning.samhi import clean_samhi

samhi = clean_samhi(
    pd.read_csv("data/raw/samhi/SAMHI Dataset.csv")
)

bridge = pd.read_csv(
    "data/raw/lookups/LSOA 11 to LSOA 21 to LAD22.csv"
)

study_area = pd.read_csv(
    "data/processed/lsoa_lookup_2021.csv"
)

# Keep only the geographic columns we need.
bridge = bridge[["LSOA11CD", "LSOA21CD"]].drop_duplicates()

# Check whether a 2011 LSOA maps to multiple 2021 LSOAs.
ambiguous = bridge.groupby("LSOA11CD")["LSOA21CD"].nunique()

print("2011 LSOAs with multiple matches:", (ambiguous > 1).sum())

# Attach the best-fit 2021 LSOA code to each SAMHI record.
mapped = samhi.merge(
    bridge,
    left_on="LSOA11_Code",
    right_on="LSOA11CD",
    how="left",
    validate="one_to_one",
)

# Compare mapped SAMHI coverage with our study area.
study_codes = set(study_area["LSOA_Code"])
mapped_codes = set(mapped["LSOA21CD"].dropna())

missing = study_codes - mapped_codes

print("Study-area LSOAs:", len(study_codes))
print("Study-area LSOAs covered by SAMHI:", len(study_codes & mapped_codes))
print("Study-area LSOAs missing SAMHI:", len(missing))
print("First 10 missing codes:", sorted(missing)[:10])

# Check whether multiple SAMHI records map to the same 2021 LSOA.
london_mapped = mapped[mapped["LSOA21CD"].isin(study_codes)]

duplicates = london_mapped["LSOA21CD"].duplicated().sum()

print("Multiple SAMHI records per 2021 LSOA:", duplicates)