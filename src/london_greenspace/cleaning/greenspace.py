"""Geospatial functions for calculating LSOA greenspace coverage."""

import geopandas as gpd
import pandas as pd


def calculate_greenspace_coverage(
    lsoas: gpd.GeoDataFrame,
    greenspace: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Calculate overlap-safe greenspace coverage for each LSOA."""
    if lsoas.crs != greenspace.crs:
        raise ValueError("LSOA and greenspace CRS must match.")

    if lsoas["LSOA_Code"].duplicated().any():
        raise ValueError("LSOA codes must be unique.")

    if lsoas.geometry.is_empty.any() or lsoas.geometry.isna().any():
        raise ValueError("LSOA geometries must not be empty or missing.")

    if not lsoas.geometry.is_valid.all():
        raise ValueError("LSOA geometries must be valid.")

    if not greenspace.geometry.is_valid.all():
        raise ValueError("Greenspace geometries must be valid.")

    records = []

    # Spatial indexing limits each LSOA to nearby greenspace polygons.
    spatial_index = greenspace.sindex

    for code, lsoa_geometry in zip(
        lsoas["LSOA_Code"],
        lsoas.geometry,
        strict=True,
    ):
        candidate_positions = spatial_index.query(
            lsoa_geometry,
            predicate="intersects",
        )

        candidates = greenspace.iloc[candidate_positions]

        if candidates.empty:
            greenspace_area = 0.0
        else:
            # Merge candidate polygons to prevent double-counting overlaps.
            combined_geometry = candidates.geometry.union_all()

            # Keep only the greenspace inside this LSOA.
            greenspace_area = combined_geometry.intersection(
                lsoa_geometry
            ).area

        lsoa_area = lsoa_geometry.area

        if lsoa_area <= 0:
            raise ValueError(f"LSOA {code} has zero or negative area.")

        records.append(
            {
                "LSOA_Code": code,
                "lsoa_area_m2": lsoa_area,
                "greenspace_area_m2": greenspace_area,
                "greenspace_pct": 100 * greenspace_area / lsoa_area,
            }
        )

    result = pd.DataFrame(records)

    if not result["greenspace_pct"].between(0, 100.000001).all():
        raise ValueError("Greenspace coverage is outside 0–100%.")

    return result