
"""Build integrated London LSOA datasets for analysis and modelling."""

from pathlib import Path

import pandas as pd

PROCESSED_DIR = Path("data/processed")
KEY = "LSOA_Code"
EXPECTED_LSOAS = 4988

DATASETS = {
    "census": "census_2021.csv",
    "samhi": "samhi_2021.csv",
    "deprivation": "deprivation_2019.csv",
    "greenspace_coverage": "greenspace_coverage_2021_lsoa.csv",
    "greenspace_accessibility": "greenspace_accessibility_2021_lsoa.csv",
    "crime": "crime_2024_2025_12m.csv",
    "prescriptions": "london_prescriptions_2024_2025_12m.csv",
}


def load_dataset(name: str, filename: str) -> pd.DataFrame:
    """Read a dataset and validate its LSOA identifiers."""
    path = PROCESSED_DIR / filename
    frame = pd.read_csv(path)

    if name == "prescriptions":
        frame = frame.rename(columns={"lsoa21": KEY})

    if KEY not in frame.columns:
        raise ValueError(f"{name}: missing {KEY} column.")

    if frame[KEY].isna().any():
        raise ValueError(f"{name}: missing LSOA codes.")

    if frame[KEY].duplicated().any():
        raise ValueError(f"{name}: duplicate LSOA codes.")

    return frame


def merge_dataset(
    base: pd.DataFrame,
    other: pd.DataFrame,
    name: str,
) -> pd.DataFrame:
    """Join a dataset without changing the London LSOA population."""
    unexpected = set(other[KEY]) - set(base[KEY])

    if unexpected:
        raise ValueError(
            f"{name}: {len(unexpected)} codes outside the study area."
        )

    overlapping = (set(base.columns) & set(other.columns)) - {KEY}

    if overlapping:
        raise ValueError(
            f"{name}: overlapping columns: {sorted(overlapping)}"
        )

    merged = base.merge(
        other,
        on=KEY,
        how="left",
        validate="one_to_one",
    )

    if len(merged) != len(base):
        raise ValueError(f"{name}: LSOA count changed during merge.")

    return merged


def main() -> None:
    """Create full and temporally restricted analytical datasets."""
    frames = {
        name: load_dataset(name, filename)
        for name, filename in DATASETS.items()
    }

    # Census defines the 4,988-LSOA study population.
    census = frames["census"]

    if len(census) != EXPECTED_LSOAS:
        raise ValueError("Expected 4,988 London LSOAs.")

    # Build the 2021 outcome and historical-predictor dataset.
    model = census.copy()

    for name in ("samhi", "deprivation"):
        model = merge_dataset(model, frames[name], name)

    model_path = PROCESSED_DIR / "london_lsoa_model_2021.csv"
    model.to_csv(model_path, index=False)

    # Add later datasets for exploratory analysis and mapping.
    integrated = model.copy()

    for name in (
        "greenspace_coverage",
        "greenspace_accessibility",
        "crime",
        "prescriptions",
    ):
        integrated = merge_dataset(
            integrated,
            frames[name],
            name,
        )

    integrated_path = PROCESSED_DIR / "london_lsoa_integrated.csv"
    integrated.to_csv(integrated_path, index=False)

    # Validate the expected missing-data pattern.
    if model["SAMHI_2021"].notna().sum() != 4653:
        raise ValueError("Unexpected number of valid SAMHI observations.")

    if model["IMD_Score"].notna().sum() != 4653:
        raise ValueError("Unexpected number of valid IMD observations.")

    if integrated["prescription_items_12m"].notna().sum() != 1042:
        raise ValueError("Unexpected prescribing coverage.")

    if integrated["reporting_months"].dropna().gt(12).any():
        raise ValueError("Prescribing reporting months exceed 12.")

    print("Model rows:", len(model))
    print("Model columns:", len(model.columns))
    print("Valid SAMHI observations:", model["SAMHI_2021"].notna().sum())
    print("Valid IMD observations:", model["IMD_Score"].notna().sum())

    print("\nIntegrated rows:", len(integrated))
    print("Integrated columns:", len(integrated.columns))
    print(
        "LSOAs with prescribing records:",
        integrated["prescription_items_12m"].notna().sum(),
    )
    print(
        "LSOAs without prescribing records:",
        integrated["prescription_items_12m"].isna().sum(),
    )

    print(f"\nSaved: {model_path}")
    print(f"Saved: {integrated_path}")


if __name__ == "__main__":
    main()
