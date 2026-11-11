from pathlib import Path

import geopandas as gpd
import pandas as pd

from london_greenspace.cleaning.crime import assign_crime_to_lsoa

crime_path = min(
    Path("data/raw/crime").rglob("*metropolitan-street.csv")
)

crime = pd.read_csv(
    crime_path,
    usecols=["Month", "Longitude", "Latitude", "LSOA code"],
)

boundaries = gpd.read_file(
    "data/processed/london_lsoa_2021.gpkg"
)

joined = assign_crime_to_lsoa(crime, boundaries)

print("Crime records:", len(crime))
print("Assigned to London LSOAs:", joined["LSOA_Code"].notna().sum())
print("Unassigned:", joined["LSOA_Code"].isna().sum())
print("Original LSOA codes missing:", crime["LSOA code"].isna().sum())

# Check whether records have usable coordinates.
missing_coordinates = crime[
    crime[["Longitude", "Latitude"]].isna().any(axis=1)
]

print("\nRecords missing coordinates:", len(missing_coordinates))

# Check how many records without source LSOAs were recovered.
recovered = joined[
    joined["LSOA code"].isna()
    & joined["LSOA_Code"].notna()
]

print("Missing source LSOAs recovered:", len(recovered))

# Examine unmatched records that still have coordinates.
unmatched = joined[
    joined["LSOA_Code"].isna()
    & joined["Longitude"].notna()
    & joined["Latitude"].notna()
]

print("Unassigned records with coordinates:", len(unmatched))

print("\nMost common original LSOAs among unmatched records:")
print(unmatched["LSOA code"].value_counts().head(10))