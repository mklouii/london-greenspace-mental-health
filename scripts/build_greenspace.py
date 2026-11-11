"""Build LSOA-level greenspace coverage from OS Open Greenspace data."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

from london_greenspace.cleaning.greenspace import (
    calculate_greenspace_coverage,
)

RAW_DIR = Path("data/raw/greenspace")
PROCESSED_DIR = Path("data/processed")
LSOA_PATH = PROCESSED_DIR / "london_lsoa_2021.gpkg"

GREENSPACE_TILES = ("TQ", "TL")
TARGET_CRS = "EPSG:27700"


def load_greenspace() -> gpd.GeoDataFrame:
    """Load and combine the TQ and TL greenspace polygons."""
    frames = []

    for tile in GREENSPACE_TILES:
        path = RAW_DIR / f"{tile}_GreenspaceSite.shp"
        greenspace = gpd.read_file(path)

        if greenspace.crs != TARGET_CRS:
            raise ValueError(f"Unexpected CRS in {path}")

        if not greenspace.geometry.is_valid.all():
            raise ValueError(f"Invalid geometries in {path}")

        frames.append(greenspace)

    combined = gpd.GeoDataFrame(
        pd.concat(frames, ignore_index=True),
        geometry="geometry",
        crs=TARGET_CRS,
    )

    if combined["id"].isna().any():
        raise ValueError("Missing greenspace feature IDs.")

    if combined["id"].duplicated().any():
        raise ValueError("Duplicate greenspace feature IDs.")

    return combined


def main() -> None:
    """Calculate and save London greenspace coverage."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    lsoas = gpd.read_file(LSOA_PATH)

    if lsoas.crs != TARGET_CRS:
        raise ValueError("Unexpected LSOA CRS.")

    if len(lsoas) != 4988:
        raise ValueError("Expected 4,988 London LSOAs.")

    greenspace = load_greenspace()

    # Dissolve the LSOAs to create the London study-area boundary.
    london_boundary = lsoas.geometry.union_all()

    # Select greenspace polygons intersecting London.
    london_greenspace = greenspace.loc[
        greenspace.geometry.intersects(london_boundary)
    ].copy()

    # Clip the polygons to our London study area.
    london_greenspace["geometry"] = (
        london_greenspace.geometry.intersection(london_boundary)
    )

    # Remove any empty geometries after clipping.
    london_greenspace = london_greenspace.loc[
        ~london_greenspace.geometry.is_empty
    ].copy()

    # Calculate total mapped greenspace coverage.
    coverage = calculate_greenspace_coverage(
        lsoas,
        london_greenspace,
    )

    # Calculate public-park coverage separately.
    public_parks = london_greenspace.loc[
        london_greenspace["function"] == "Public Park Or Garden"
    ].copy()

    park_coverage = calculate_greenspace_coverage(
        lsoas,
        public_parks,
    )

    park_coverage = park_coverage[
        ["LSOA_Code", "greenspace_area_m2", "greenspace_pct"]
    ].rename(
        columns={
            "greenspace_area_m2": "public_park_area_m2",
            "greenspace_pct": "public_park_pct",
        }
    )

    coverage = coverage.merge(
        park_coverage,
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if len(coverage) != len(lsoas):
        raise ValueError("LSOA count changed during processing.")

    # Save the LSOA-level analytical features.
    coverage_path = PROCESSED_DIR / "greenspace_coverage_2021_lsoa.csv"
    coverage.to_csv(coverage_path, index=False)

    # Save clipped greenspace geometries for future mapping.
    geometry_path = PROCESSED_DIR / "london_greenspace.gpkg"
    london_greenspace.to_file(
        geometry_path,
        layer="greenspace",
        driver="GPKG",
    )

    print("London LSOAs:", len(lsoas))
    print("Combined greenspace features:", len(greenspace))
    print("Clipped London greenspace features:", len(london_greenspace))
    print(
        "LSOAs with mapped greenspace:",
        (coverage["greenspace_area_m2"] > 0).sum(),
    )
    print(
        "LSOAs with public parks:",
        (coverage["public_park_area_m2"] > 0).sum(),
    )
    print(
        "Total unique greenspace area (km²):",
        round(coverage["greenspace_area_m2"].sum() / 1e6, 3),
    )
    print(f"Saved: {coverage_path}")
    print(f"Saved: {geometry_path}")


if __name__ == "__main__":
    main()