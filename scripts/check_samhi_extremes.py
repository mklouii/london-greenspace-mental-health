"""Inspect extreme SAMHI values without changing the data."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    samhi = pd.read_csv(PROCESSED_DIR / "samhi_2021.csv")
    lookup = pd.read_csv(PROCESSED_DIR / "lsoa_lookup_2021.csv")

    data = samhi.merge(
        lookup[["LSOA_Code", "LSOA_Name", "LAD_Name"]],
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if data[["LSOA_Name", "LAD_Name"]].isna().any().any():
        raise ValueError("Some SAMHI rows have no neighbourhood lookup.")

    observed = data.dropna(subset=["SAMHI_2021"]).copy()

    columns = [
        "LSOA_Code",
        "LSOA_Name",
        "LAD_Name",
        "SAMHI_2021",
        "SAMHI_Decile_2021",
    ]

    print("HIGHEST 10 SAMHI SCORES")
    print(
        observed.nlargest(10, "SAMHI_2021")[columns]
        .to_string(index=False)
    )

    print("\nLOWEST 10 SAMHI SCORES")
    print(
        observed.nsmallest(10, "SAMHI_2021")[columns]
        .to_string(index=False)
    )

    print("\nSELECTED QUANTILES")
    print(
        observed["SAMHI_2021"]
        .quantile([0, 0.01, 0.05, 0.5, 0.95, 0.99, 1])
        .round(3)
        .to_string()
    )

    print("\nNo observations have been removed or modified.")


if __name__ == "__main__":
    main()