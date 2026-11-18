"""Combine validated neighbourhood datasets for analysis."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = DATA_DIR / "analysis_table_2021.csv"

INPUTS = {
    "samhi": "samhi_2021.csv",
    "census": "census_2021.csv",
    "deprivation": "deprivation_2019.csv",
    "greenspace_coverage": "greenspace_coverage_2021_lsoa.csv",
    "greenspace_accessibility": "greenspace_accessibility_2021_lsoa.csv",
    "park_buffers": "park_buffers_2021_lsoa.csv",
}


def read_unique_lsoas(filename: str) -> pd.DataFrame:
    """Read a table and require one non-missing code per row."""
    frame = pd.read_csv(DATA_DIR / filename)

    if "LSOA_Code" not in frame.columns:
        raise ValueError(f"{filename}: missing LSOA_Code column.")

    if frame["LSOA_Code"].isna().any():
        raise ValueError(f"{filename}: missing LSOA codes.")

    if frame["LSOA_Code"].duplicated().any():
        raise ValueError(f"{filename}: duplicate LSOA codes.")

    return frame


def main() -> None:
    analysis = read_unique_lsoas("lsoa_lookup_2021.csv")
    study_codes = set(analysis["LSOA_Code"])

    if len(analysis) != 4988:
        raise ValueError("Expected 4,988 study neighbourhoods.")

    # Start from the study lookup so no neighbourhood disappears
    # simply because an outcome or feature is missing.
    for name, filename in INPUTS.items():
        features = read_unique_lsoas(filename)
        feature_codes = set(features["LSOA_Code"])

        missing_codes = study_codes - feature_codes
        extra_codes = feature_codes - study_codes

        if missing_codes or extra_codes:
            raise ValueError(
                f"{name}: geographic coverage differs from the study. "
                f"Missing codes: {len(missing_codes)}; "
                f"extra codes: {len(extra_codes)}."
            )

        overlapping_columns = (
            set(analysis.columns) & set(features.columns)
        ) - {"LSOA_Code"}

        if overlapping_columns:
            raise ValueError(
                f"{name}: overlapping columns: "
                f"{sorted(overlapping_columns)}"
            )

        analysis = analysis.merge(
            features,
            on="LSOA_Code",
            how="left",
            validate="one_to_one",
        )

        print(f"Joined {name}: {len(analysis):,} rows")

    # These columns describe availability and provenance.
        analysis = analysis.copy()
    # They must not be treated as model predictors.
    analysis["has_samhi_2021"] = analysis["SAMHI_2021"].notna()
    analysis["samhi_year"] = 2021
    analysis["lsoa_geography_year"] = 2021

    # An investigation flag, not an instruction to remove the area.
    analysis["samhi_extreme_review"] = analysis["LSOA_Code"].eq(
        "E01004732"
    )

    unchanged = analysis["CHGIND"].eq("U")

    if not analysis["has_samhi_2021"].eq(unchanged).all():
        raise ValueError(
            "Target availability differs from the boundary-change rule."
        )

    if len(analysis) != 4988 or not analysis["LSOA_Code"].is_unique:
        raise ValueError("The final table has invalid geographic coverage.")

    analysis = analysis.sort_values("LSOA_Code").reset_index(drop=True)

    print("\nFINAL TABLE")
    print(f"Rows: {len(analysis):,}")
    print(f"Columns: {len(analysis.columns):,}")
    print(f"Observed targets: {analysis['has_samhi_2021'].sum():,}")
    print(f"Missing targets: {(~analysis['has_samhi_2021']).sum():,}")

    missing = analysis.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    print("\nCOLUMNS WITH MISSING VALUES")
    if missing.empty:
        print("None")
    else:
        print(missing.to_string())

    analysis.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()