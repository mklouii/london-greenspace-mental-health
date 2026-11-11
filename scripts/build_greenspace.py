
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
    """Load, combine and deduplicate TQ and TL greenspace polygons."""
    frames = []

    for tile in GREENSPACE_TILES:
        path = RAW_DIR / f"{tile}_GreenspaceSite.shp"
        greenspace = gpd.read_file(path)

        if greenspace.crs != TARGET_CRS:
            raise ValueError(f"Unexpected CRS in {path}")

        if greenspace.geometry.isna().any() or greenspace.geometry.is_empty.any():
            raise ValueError(f"Missing or empty geometries in {path}")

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

    # A site may appear in both OS grid tiles.
    # Only remove duplicates when their geometry and classification agree.
    duplicates = combined.loc[
        combined["id"].duplicated(keep=False)
    ]

    for _, group in duplicates.groupby("id"):
        first = group.iloc[0]

        if not all(
            geometry.equals(first.geometry)
            for geometry in group.geometry
        ):
            raise ValueError(
                f"Conflicting geometries for greenspace site {first['id']}"
            )

        if group["function"].nunique(dropna=False) != 1:
            raise ValueError(
                f"Conflicting classifications for greenspace site {first['id']}"
            )

    duplicate_count = combined["id"].duplicated().sum()

    combined = combined.drop_duplicates(
        subset="id"
    ).reset_index(drop=True)

    print("Duplicate greenspace sites removed:", duplicate_count)
    print("Unique greenspace sites:", len(combined))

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

    # Combine LSOA polygons to define the London study area.
    london_boundary = lsoas.geometry.union_all()

    # Select greenspace features intersecting London.
    london_greenspace = greenspace.loc[
        greenspace.geometry.intersects(london_boundary)
    ].copy()

    # Clip greenspace polygons to the London study boundary.
    london_greenspace["geometry"] = (
        london_greenspace.geometry.intersection(london_boundary)
    )

    # Remove empty geometries produced by clipping.
    london_greenspace = london_greenspace.loc[
        ~london_greenspace.geometry.is_empty
    ].copy()

    # Calculate total greenspace coverage.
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

    if coverage.isna().any().any():
        raise ValueError("Missing values in greenspace coverage.")

    if (
        coverage["public_park_area_m2"]
        > coverage["greenspace_area_m2"] + 1e-6
    ).any():
        raise ValueError("Public-park area exceeds total greenspace area.")

    # Save LSOA-level greenspace features.
    coverage_path = PROCESSED_DIR / "greenspace_coverage_2021_lsoa.csv"
    coverage.to_csv(coverage_path, index=False)

    # Save clipped greenspace geometries for mapping.
    geometry_path = PROCESSED_DIR / "london_greenspace.gpkg"
    london_greenspace.to_file(
        geometry_path,
        layer="greenspace",
        driver="GPKG",
    )

    print("\nLondon LSOAs:", len(lsoas))
    print("Combined unique greenspace features:", len(greenspace))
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

    print(
        "Total public-park area (km²):",
        round(coverage["public_park_area_m2"].sum() / 1e6, 3),
    )

    print(f"\nSaved: {coverage_path}")
    print(f"Saved: {geometry_path}")


if __name__ == "__main__":
    main()
