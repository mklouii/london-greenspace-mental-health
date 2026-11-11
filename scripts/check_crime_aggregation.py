from pathlib import Path

import geopandas as gpd
import pandas as pd

from london_greenspace.cleaning.crime import aggregate_spatial_crime

crime_path = min(
    Path("data/raw/crime").rglob("*metropolitan-street.csv")
)

crime = pd.read_csv(
    crime_path,
    usecols=["Month", "Longitude", "Latitude"],
)

boundaries = gpd.read_file(
    "data/processed/london_lsoa_2021.gpkg"
)

counts = aggregate_spatial_crime(crime, boundaries)

print("Crime file:", crime_path.name)
print("LSOAs with recorded crimes:", len(counts))
print("Total assigned crimes:", counts["Crime_Count"].sum())
print("\nSample:")
print(counts.head())