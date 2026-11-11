from pathlib import Path

import pandas as pd

INPUT_PATH = Path("data/processed/crime_monthly_2022_2025.csv")
OUTPUT_PATH = Path("data/processed/crime_2024_2025_12m.csv")

START_MONTH = "2024-05"
END_MONTH = "2025-04"


def main() -> None:
    """Summarise 12 months of crime counts for each 2021 LSOA."""

    crime = pd.read_csv(INPUT_PATH)

    # Select the original dissertation's 12-month period.
    period = crime[
        crime["Month"].between(START_MONTH, END_MONTH)
    ].copy()

    # Verify that the full period is present.
    expected_months = set(
        pd.period_range(START_MONTH, END_MONTH, freq="M")
        .astype(str)
    )

    actual_months = set(period["Month"])

    if actual_months != expected_months:
        raise ValueError("Crime data has missing or unexpected months.")

    if period.groupby("LSOA_Code")["Month"].nunique().ne(12).any():
        raise ValueError("Some LSOAs do not have all 12 months.")

    # Add monthly counts together for each neighbourhood.
    summary = (
        period.groupby("LSOA_Code", as_index=False)["Crime_Count"]
        .sum()
        .rename(columns={"Crime_Count": "Total_Crimes_12m"})
    )

    if len(summary) != 4988:
        raise ValueError("Expected 4,988 LSOAs in crime summary.")

    summary.to_csv(OUTPUT_PATH, index=False)

    print("Period:", START_MONTH, "to", END_MONTH)
    print("LSOAs:", len(summary))
    print("Total crimes:", summary["Total_Crimes_12m"].sum())
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()