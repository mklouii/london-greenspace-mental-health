"""Build London boundaries from full-resolution 2021 LSOA polygons."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BOUNDARY_PATH = (
    PROJECT_ROOT
    / "data/raw/boundaries/lsoa_2021_bfc"
    / "BFC_2021_Lower_layer_Super_Output_Area_(Boundary).shp"
)

LOOKUP_PATH = (
    PROJECT_ROOT / "data/processed/lsoa_lookup_2021.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data/processed/london_lsoa_2021.gpkg"
)

TARGET_CRS = "EPSG:27700"


def main() -> None:
    lookup = pd.read_csv(
        LOOKUP_PATH,
        usecols=["LSOA_Code"],
        dtype={"LSOA_Code": "string"},
    )

    if (
        lookup["LSOA_Code"].isna().any()
        or lookup["LSOA_Code"].duplicated().any()
        or len(lookup) != 4988
    ):
        raise ValueError("Invalid study-area lookup.")

    boundaries = gpd.read_file(BOUNDARY_PATH)

    if "CODE" not in boundaries.columns:
        raise ValueError("Boundary file has no CODE column.")

    if boundaries.crs is None:
        raise ValueError("Boundary file has no coordinate reference system.")

    if (
        boundaries["CODE"].isna().any()
        or boundaries["CODE"].duplicated().any()
    ):
        raise ValueError("Missing or duplicate source boundary codes.")

    london = boundaries.loc[
        boundaries["CODE"].isin(lookup["LSOA_Code"]),
        ["CODE", "geometry"],
    ].rename(columns={"CODE": "LSOA_Code"})

    expected = set(lookup["LSOA_Code"])
    actual = set(london["LSOA_Code"])

    if actual != expected:
        missing = sorted(expected - actual)
        raise ValueError(f"Missing study boundaries: {missing[:10]}")

    london = london.to_crs(TARGET_CRS)

    if london.geometry.isna().any() or london.geometry.is_empty.any():
        raise ValueError("Missing or empty London geometries.")

    if not london.geometry.is_valid.all():
        raise ValueError("Invalid London geometries.")

    areas = london.geometry.area

    if areas.le(0).any():
        raise ValueError("Non-positive London polygon areas.")

    london = london.sort_values("LSOA_Code").reset_index(drop=True)

    # Explicitly replace the derived boundary file.
    # The downloaded source shapefile remains unchanged.
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    london.to_file(
        OUTPUT_PATH,
        layer="london_lsoa_2021",
        driver="GPKG",
        mode="w",
    )

    print(f"Source polygons: {len(boundaries):,}")
    print(f"London polygons: {len(london):,}")
    print(f"Output CRS: {london.crs}")
    print(f"Total London area: {areas.sum() / 1_000_000:,.3f} km²")

    print("\nPolygon area summary (m²):")
    print(areas.describe().round(2).to_string())

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()