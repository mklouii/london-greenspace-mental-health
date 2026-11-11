from pathlib import Path

import geopandas as gpd
import pandas as pd

BOUNDARY_PATH = Path(
    "data/raw/boundaries/LSOA_2021_EW_BSC_V4.shp"
)
LOOKUP_PATH = Path("data/processed/lsoa_lookup_2021.csv")
OUTPUT_PATH = Path("data/processed/london_lsoa_2021.gpkg")


def main() -> None:
    """Build a London-only boundary dataset for our study area."""

    # Load the authoritative list of study-area LSOAs.
    lookup = pd.read_csv(
        LOOKUP_PATH,
        usecols=["LSOA_Code"],
        dtype={"LSOA_Code": "string"},
    )

    # Load the 2021 boundary polygons.
    boundaries = gpd.read_file(BOUNDARY_PATH)

    print("Source polygons:", len(boundaries))
    print("Source CRS:", boundaries.crs)
    print("Boundary columns:", boundaries.columns.tolist())

    # Check the fields before proceeding.
    if "LSOA21CD" not in boundaries.columns:
        raise ValueError("Boundary file has no LSOA21CD column.")

    if boundaries.crs is None:
        raise ValueError("Boundary file has no coordinate reference system.")

    if boundaries["LSOA21CD"].duplicated().any():
        raise ValueError("Duplicate LSOA codes in boundary file.")

    # Keep only the LSOAs in our London study area.
    london = boundaries[
        boundaries["LSOA21CD"].isin(lookup["LSOA_Code"])
    ].copy()

    london = london.rename(
        columns={"LSOA21CD": "LSOA_Code"}
    )

    # Verify complete coverage.
    expected = set(lookup["LSOA_Code"])
    actual = set(london["LSOA_Code"])
    missing = expected - actual

    print("Expected London LSOAs:", len(expected))
    print("Matched London polygons:", len(london))
    print("Missing LSOAs:", len(missing))

    if missing:
        raise ValueError(
            f"Missing boundary polygons: {sorted(missing)[:10]}"
        )

    # Keep only the identifier and geometry.
    london = london[["LSOA_Code", "geometry"]]

    # Use British National Grid for spatial analysis.
    london = london.to_crs(epsg=27700)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    london.to_file(OUTPUT_PATH, driver="GPKG")

    print("Saved:", OUTPUT_PATH)
    print("Output CRS:", london.crs)


if __name__ == "__main__":
    main()