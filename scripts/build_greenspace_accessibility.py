
"""Build LSOA-level distance-to-greenspace accessibility measures."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

from london_greenspace.cleaning.greenspace import calculate_accessibility

RAW_DIR = Path("data/raw/greenspace")
PROCESSED_DIR = Path("data/processed")
LSOA_PATH = PROCESSED_DIR / "london_lsoa_2021.gpkg"
OUTPUT_PATH = PROCESSED_DIR / "greenspace_accessibility_2021_lsoa.csv"

TILES = ("TQ", "TL")
TARGET_CRS = "EPSG:27700"


def load_tiles(layer: str) -> gpd.GeoDataFrame:
    """Load and combine the TQ and TL shapefiles for a given layer."""
    frames = []

    for tile in TILES:
        path = RAW_DIR / f"{tile}_{layer}.shp"
        frame = gpd.read_file(path)

        if frame.crs != TARGET_CRS:
            raise ValueError(f"Unexpected CRS in {path}")

        if frame.geometry.isna().any() or frame.geometry.is_empty.any():
            raise ValueError(f"Missing or empty geometries in {path}")

        if not frame.geometry.is_valid.all():
            raise ValueError(f"Invalid geometries in {path}")

        frames.append(frame)

    return gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs=TARGET_CRS,
    )


def main() -> None:
    """Calculate and save nearest pedestrian-accessible entrance distances."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    lsoas = gpd.read_file(LSOA_PATH)

    if len(lsoas) != 4988:
        raise ValueError("Expected 4,988 London LSOAs.")

    sites = load_tiles("GreenspaceSite")
    access_points = load_tiles("AccessPoint")

    if access_points["id"].duplicated().any():
        raise ValueError("Duplicate access-point IDs.")

    if access_points["id"].isna().any():
        raise ValueError("Missing access-point IDs.")

    accessibility = calculate_accessibility(
        lsoas,
        access_points,
        sites,
    )

    # Match the ordering used in the LSOA boundary dataset.
    accessibility = lsoas[["LSOA_Code"]].merge(
        accessibility,
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    distance_columns = [
        "nearest_greenspace_access_m",
        "nearest_public_park_access_m",
    ]

    if accessibility[distance_columns].isna().any().any():
        raise ValueError("Some LSOAs have missing accessibility distances.")

    if (
        accessibility["nearest_public_park_access_m"]
        < accessibility["nearest_greenspace_access_m"] - 1e-6
    ).any():
        raise ValueError(
            "Public-park distance cannot be less than all-greenspace distance."
        )

    accessibility.to_csv(OUTPUT_PATH, index=False)

    print("London LSOAs:", len(lsoas))
    print("Greenspace sites:", len(sites))
    print("Access points:", len(access_points))

    print("\nDistance summaries (metres):")
    print(
        accessibility[distance_columns]
        .describe()
        .round(2)
        .to_string()
    )

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
