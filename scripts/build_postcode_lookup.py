
"""Build a London postcode-to-2021-LSOA lookup from ONSPD."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

ONSPD_DIR = Path(
    "data/raw/prescriptions/ONSPD_MAY_2025/Data/multi_csv"
)

BOUNDARIES_PATH = Path("data/processed/london_lsoa_2021.gpkg")
OUTPUT_PATH = Path("data/processed/london_postcode_lsoa_2021.csv")


def main() -> None:
    """Extract postcodes belonging to London 2021 LSOAs."""

    if not ONSPD_DIR.is_dir():
        raise FileNotFoundError(
            f"ONSPD directory does not exist: {ONSPD_DIR}"
        )

    boundaries = gpd.read_file(BOUNDARIES_PATH)

    lsoa_columns = [
    column
    for column in boundaries.columns
    if column.lower() in {"lsoa21cd", "lsoa21", "lsoa_code"}
]

    if len(lsoa_columns) != 1:
        raise ValueError(
            "Could not identify a unique 2021 LSOA code column. "
            f"Available columns: {list(boundaries.columns)}"
        )

    london_lsoas = set(
        boundaries[lsoa_columns[0]].dropna().astype(str)
    )

    print("London LSOAs:", len(london_lsoas))

    files = sorted(ONSPD_DIR.glob("ONSPD_MAY_2025_UK_*.csv"))

    if not files:
        raise FileNotFoundError("No ONSPD CSV files found.")

    print("ONSPD files found:", len(files))

    matched_frames = []

    for index, path in enumerate(files, start=1):
        for chunk in pd.read_csv(
            path,
            usecols=["pcds", "lsoa21", "doterm"],
            dtype="string",
            chunksize=100_000,
            low_memory=False,
        ):
            matched = chunk.loc[
                chunk["lsoa21"].isin(london_lsoas)
            ]

            if not matched.empty:
                matched_frames.append(matched.copy())

        print(f"Processed {index}/{len(files)}: {path.name}")

    if not matched_frames:
        raise ValueError("No London postcodes were matched.")

    lookup = pd.concat(matched_frames, ignore_index=True)

    if lookup["pcds"].duplicated().any():
        raise ValueError("Duplicate postcodes found in ONSPD lookup.")

    lookup = lookup.sort_values("pcds").reset_index(drop=True)

    represented_lsoas = lookup["lsoa21"].nunique()

    if represented_lsoas != len(london_lsoas):
        print(
            "Warning: Not all London LSOAs have a matching postcode."
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    lookup.to_csv(OUTPUT_PATH, index=False)

    print()
    print("Postcode lookup completed.")
    print("London postcodes:", len(lookup))
    print("London LSOAs represented:", represented_lsoas)
    print("Expected London LSOAs:", len(london_lsoas))
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
