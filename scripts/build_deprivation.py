from pathlib import Path

import pandas as pd

from london_greenspace.cleaning.deprivation import clean_deprivation

RAW_PATH = Path("data/raw/deprivation/2019 Deprivation Scores.csv")
LOOKUP_DIR = Path("data/raw/lookups")
STUDY_PATH = Path("data/processed/lsoa_lookup_2021.csv")
OUTPUT_PATH = Path("data/processed/deprivation_2019.csv")


def main():
    deprivation = clean_deprivation(pd.read_csv(RAW_PATH))

    matches = list(LOOKUP_DIR.glob("*Exact_Fit_Lookup*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one exact-fit lookup, found {len(matches)}."
        )

    lookup = pd.read_csv(matches[0])
    study = pd.read_csv(STUDY_PATH)[["LSOA_Code"]]

    mapping = lookup.loc[
        lookup["LSOA21CD"].isin(study["LSOA_Code"]),
        ["LSOA11CD", "LSOA21CD", "CHGIND"],
    ].drop_duplicates()

    unchanged = mapping.loc[mapping["CHGIND"] == "U"].copy()

    unchanged = unchanged.merge(
        deprivation,
        left_on="LSOA11CD",
        right_on="LSOA11_Code",
        how="left",
        validate="one_to_one",
    )

    if unchanged["IMD_Score"].isna().any():
        raise ValueError("Some unchanged LSOAs have no IMD score.")

    result = study.merge(
        unchanged[
            [
                "LSOA21CD",
                "IMD_Score",
                "Income_Deprivation",
                "Crime_Deprivation",
            ]
        ],
        left_on="LSOA_Code",
        right_on="LSOA21CD",
        how="left",
        validate="one_to_one",
    )

    result = result.drop(columns="LSOA21CD")

    if len(result) != 4988 or not result["LSOA_Code"].is_unique:
        raise ValueError("Invalid deprivation geographic coverage.")

    if result["IMD_Score"].notna().sum() != 4653:
        raise ValueError("Unexpected number of matched IMD scores.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT_PATH, index=False)

    print("Saved:", OUTPUT_PATH)
    print("Total LSOAs:", len(result))
    print("IMD scores available:", result["IMD_Score"].notna().sum())
    print("IMD scores missing:", result["IMD_Score"].isna().sum())


if __name__ == "__main__":
    main()