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

def calculate_accessibility(
    lsoas: gpd.GeoDataFrame,
    access_points: gpd.GeoDataFrame,
    sites: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Calculate straight-line distance to pedestrian-accessible entrances."""
    if lsoas.crs is None or lsoas.crs.to_epsg() != 27700:
        raise ValueError("LSOAs must use EPSG:27700.")

    if access_points.crs != lsoas.crs or sites.crs != lsoas.crs:
        raise ValueError("All datasets must use the same CRS.")

    if lsoas["LSOA_Code"].duplicated().any():
        raise ValueError("LSOA codes must be unique.")

    if sites["id"].isna().any() or sites["id"].duplicated().any():
        raise ValueError("Site IDs must be present and unique.")

    if access_points["refToGSite"].isna().any():
        raise ValueError("Access-point site references must not be missing.")

    if (
        lsoas.geometry.isna().any()
        or lsoas.geometry.is_empty.any()
        or not lsoas.geometry.is_valid.all()
    ):
        raise ValueError("LSOA geometries must be valid and non-empty.")

    # Attach each greenspace site's classification to its access points.
    site_types = sites[["id", "function"]].rename(
        columns={"id": "refToGSite"}
    )

    linked = access_points.merge(
        site_types,
        on="refToGSite",
        how="left",
        validate="many_to_one",
    )

    if linked["function"].isna().any():
        raise ValueError("Some access points have unmatched site references.")

    # Include entrances that allow pedestrian access.
    pedestrian = linked.loc[
        linked["accessType"].isin(
            ["Pedestrian", "Motor Vehicle And Pedestrian"]
        )
    ].copy()

    # Public parks are a subset of pedestrian-accessible greenspace.
    parks = pedestrian.loc[
        pedestrian["function"] == "Public Park Or Garden"
    ].copy()

    if pedestrian.empty or parks.empty:
        raise ValueError("No qualifying greenspace or park access points.")

    # A representative point is guaranteed to lie inside its LSOA polygon.
    origins = lsoas[["LSOA_Code", "geometry"]].copy()
    origins["geometry"] = origins.geometry.representative_point()

    def nearest_distances(
        destinations: gpd.GeoDataFrame,
        output_column: str,
    ) -> pd.DataFrame:
        """Find the nearest destination and return its distance in metres."""
        joined = gpd.sjoin_nearest(
            origins,
            destinations[["geometry"]],
            how="left",
            distance_col=output_column,
        )

        # Equidistant destinations can produce multiple rows per LSOA.
        return (
            joined.groupby("LSOA_Code", as_index=False)[output_column]
            .min()
        )

    all_distances = nearest_distances(
        pedestrian,
        "nearest_greenspace_access_m",
    )

    park_distances = nearest_distances(
        parks,
        "nearest_public_park_access_m",
    )

    result = all_distances.merge(
        park_distances,
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if len(result) != len(lsoas):
        raise ValueError("Accessibility results have an unexpected row count.")

    distance_columns = [
        "nearest_greenspace_access_m",
        "nearest_public_park_access_m",
    ]

    if result[distance_columns].isna().any().any():
        raise ValueError("Accessibility distances must not be missing.")

    if (result[distance_columns] < 0).any().any():
        raise ValueError("Accessibility distances must not be negative.")

    return result