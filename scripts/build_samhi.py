from pathlib import Path

import pandas as pd

from london_greenspace.cleaning.samhi import clean_samhi

SAMHI_PATH = Path("data/raw/samhi/SAMHI Dataset.csv")
LOOKUP_DIR = Path("data/raw/lookups")
OUTPUT_PATH = Path("data/processed/samhi_2021.csv")

matches = list(LOOKUP_DIR.glob("*Exact_Fit_Lookup*.csv"))

if len(matches) != 1:
    raise FileNotFoundError(
        f"Expected one exact-fit lookup CSV, found {len(matches)}."
    )

lookup_path = matches[0]

samhi = clean_samhi(pd.read_csv(SAMHI_PATH))
lookup = pd.read_csv(lookup_path)

study_area = pd.read_csv(
    "data/processed/lsoa_lookup_2021.csv"
)[["LSOA_Code"]]

# Keep only the geographic relationships for our study area.
mapping = lookup[
    lookup["LSOA21CD"].isin(study_area["LSOA_Code"])
][["LSOA11CD", "LSOA21CD", "CHGIND"]].drop_duplicates()

# Only unchanged boundaries receive a directly observed SAMHI value.
unchanged = mapping[mapping["CHGIND"] == "U"].copy()

unchanged = unchanged.merge(
    samhi,
    left_on="LSOA11CD",
    right_on="LSOA11_Code",
    how="left",
    validate="one_to_one",
)

if unchanged["SAMHI_2021"].isna().any():
    raise ValueError("Some unchanged LSOAs have no SAMHI observation.")

# One boundary-change category per 2021 LSOA.
categories = mapping[
    ["LSOA21CD", "CHGIND"]
].drop_duplicates()

if categories["LSOA21CD"].duplicated().any():
    raise ValueError("Conflicting change categories for 2021 LSOAs.")

result = study_area.merge(
    categories,
    left_on="LSOA_Code",
    right_on="LSOA21CD",
    how="left",
    validate="one_to_one",
)

result = result.merge(
    unchanged[["LSOA21CD", "SAMHI_2021", "SAMHI_Decile_2021"]],
    on="LSOA21CD",
    how="left",
    validate="one_to_one",
)

result = result[
    ["LSOA_Code", "CHGIND", "SAMHI_2021", "SAMHI_Decile_2021"]
]

if len(result) != 4988:
    raise ValueError(f"Expected 4,988 LSOAs, found {len(result)}.")

if result["LSOA_Code"].duplicated().any():
    raise ValueError("Duplicate 2021 LSOA codes.")

if result["CHGIND"].isna().any():
    raise ValueError("Some LSOAs have no boundary-change category.")

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
result.to_csv(OUTPUT_PATH, index=False)

print("Saved:", OUTPUT_PATH)
print("Total LSOAs:", len(result))
print("SAMHI values available:", result["SAMHI_2021"].notna().sum())
print("SAMHI values missing:", result["SAMHI_2021"].isna().sum())
print(result["CHGIND"].value_counts().sort_index())