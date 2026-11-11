import geopandas as gpd
import pandas as pd


def clean_monthly_crime(df: pd.DataFrame) -> pd.DataFrame:
    """Count street-crime records by source LSOA for one month."""
    required = {"Month", "LSOA code", "Crime type"}

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing crime columns: {sorted(missing)}")

    crime = df[["Month", "LSOA code", "Crime type"]].copy()

    # Keep track of records without a geographic identifier.
    missing_lsoa = crime["LSOA code"].isna().sum()

    if missing_lsoa:
        print(f"Excluded {missing_lsoa:,} records without LSOA codes.")

    crime = crime.dropna(subset=["LSOA code"])

    counts = (
        crime.groupby(["Month", "LSOA code"])
        .size()
        .reset_index(name="Crime_Count")
    )

    return counts.rename(columns={"LSOA code": "Source_LSOA_Code"})

def assign_crime_to_lsoa(
    crime: pd.DataFrame,
    boundaries: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Assign crime records with valid coordinates to 2021 LSOAs."""

    required = {"Longitude", "Latitude", "Month"}
    missing = required - set(crime.columns)

    if missing:
        raise ValueError(f"Missing crime columns: {sorted(missing)}")

    if boundaries.crs is None:
        raise ValueError("Boundaries must have a defined CRS.")

    if not {"LSOA_Code", "geometry"}.issubset(boundaries.columns):
        raise ValueError("Boundaries must contain LSOA_Code and geometry.")

    # Work on a copy so we don't modify the original DataFrame.
    valid = crime.copy()

    # Convert coordinate columns to numbers.
    valid["Longitude"] = pd.to_numeric(
        valid["Longitude"], errors="coerce"
    )
    valid["Latitude"] = pd.to_numeric(
        valid["Latitude"], errors="coerce"
    )

    # Remove records that cannot be mapped.
    valid = valid.dropna(subset=["Longitude", "Latitude"])

    # Create points using longitude/latitude (WGS84).
    points = gpd.GeoDataFrame(
        valid,
        geometry=gpd.points_from_xy(
            valid["Longitude"],
            valid["Latitude"],
        ),
        crs="EPSG:4326",
    )

    # Convert points to the boundaries' coordinate system.
    points = points.to_crs(boundaries.crs)

    # Assign each point to its containing LSOA.
    joined = gpd.sjoin(
        points,
        boundaries[["LSOA_Code", "geometry"]],
        how="left",
        predicate="within",
    )

    return joined

def aggregate_spatial_crime(
    crime: pd.DataFrame,
    boundaries: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Count crime incidents by month and 2021 London LSOA."""

    assigned = assign_crime_to_lsoa(crime, boundaries)

    # Exclude points that do not match our study-area polygons.
    matched = assigned.dropna(subset=["LSOA_Code"])

    # Count crime records within each LSOA for each month.
    counts = (
        matched.groupby(["Month", "LSOA_Code"])
        .size()
        .reset_index(name="Crime_Count")
    )

    return counts