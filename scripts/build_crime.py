from pathlib import Path

import geopandas as gpd
import pandas as pd

from london_greenspace.cleaning.crime import assign_crime_to_lsoa

CRIME_DIR = Path("data/raw/crime")
BOUNDARIES_PATH = Path("data/processed/london_lsoa_2021.gpkg")
OUTPUT_DIR = Path("data/processed")

START_MONTH = "2022-05"
END_MONTH = "2025-04"

FORCES = ("metropolitan", "city-of-london")


def main() -> None:
    """Aggregate 36 months of street crime into 2021 London LSOAs."""

    boundaries = gpd.read_file(BOUNDARIES_PATH)
    months = pd.period_range(START_MONTH, END_MONTH, freq="M")

    monthly_counts = []
    audit_rows = []

    for month in months:
        month_str = str(month)

        for force in FORCES:
            filename = f"{month_str}-{force}-street.csv"
            matches = list(CRIME_DIR.rglob(filename))

            if len(matches) != 1:
                raise ValueError(
                    f"Expected one copy of {filename}, found {len(matches)}"
                )

            crime = pd.read_csv(
                matches[0],
                usecols=["Month", "Longitude", "Latitude"],
            )

            # Confirm that the file contains the expected month.
            if crime["Month"].isna().any():
                raise ValueError(f"Missing Month values in {filename}")

            if not crime["Month"].eq(month_str).all():
                raise ValueError(f"Unexpected Month values in {filename}")

            assigned = assign_crime_to_lsoa(crime, boundaries)

            matched = assigned.dropna(subset=["LSOA_Code"])

            counts = (
                matched.groupby(["Month", "LSOA_Code"])
                .size()
                .reset_index(name="Crime_Count")
            )

            monthly_counts.append(counts)

            audit_rows.append(
                {
                    "Month": month_str,
                    "Force": force,
                    "Total_Records": len(crime),
                    "Missing_Coordinates": len(crime) - len(assigned),
                    "Unmatched_Locations": len(assigned) - len(matched),
                    "Assigned_Records": len(matched),
                }
            )

            print(
                f"{month_str} | {force} | "
                f"{len(matched):,} assigned"
            )

    # Combine the two police forces and all 36 months.
    combined = pd.concat(monthly_counts, ignore_index=True)

    combined = (
        combined.groupby(["Month", "LSOA_Code"], as_index=False)[
            "Crime_Count"
        ]
        .sum()
    )

    # Include zero counts for study-area LSOAs with no matched records.
    all_months = pd.Index(
        [str(month) for month in months],
        name="Month",
    )
    all_lsoas = pd.Index(
        boundaries["LSOA_Code"],
        name="LSOA_Code",
    )

    complete_index = pd.MultiIndex.from_product(
        [all_months, all_lsoas]
    )

    combined = (
        combined.set_index(["Month", "LSOA_Code"])
        .reindex(complete_index, fill_value=0)
        .reset_index()
    )

    audit = pd.DataFrame(audit_rows)

    # Check that no records disappeared during aggregation.
    if combined["Crime_Count"].sum() != audit["Assigned_Records"].sum():
        raise ValueError("Crime counts do not match audit totals.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    combined.to_csv(
        OUTPUT_DIR / "crime_monthly_2022_2025.csv",
        index=False,
    )

    audit.to_csv(
        OUTPUT_DIR / "crime_processing_audit.csv",
        index=False,
    )

    print("\nProcessing complete.")
    print("Monthly crime rows:", len(combined))
    print("Total assigned crimes:", combined["Crime_Count"].sum())
    print("Audit rows:", len(audit))


if __name__ == "__main__":
    main()