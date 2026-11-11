from pathlib import Path

import pandas as pd

CRIME_DIR = Path("data/raw/crime")
LOOKUP_DIR = Path("data/raw/lookups")

# Find one Metropolitan Police street-crime file.
crime_path = min(
    CRIME_DIR.rglob("*metropolitan-street.csv")
)

# Load only the geographic identifiers.
crime = pd.read_csv(crime_path, usecols=["LSOA code"])

samhi_lookup = pd.read_csv(
    "data/raw/lookups/LSOA 11 to LSOA 21 to LAD22.csv",
    usecols=["LSOA11CD", "LSOA21CD"],
)

study = pd.read_csv(
    "data/processed/lsoa_lookup_2021.csv",
    usecols=["LSOA_Code"],
)

codes = set(crime["LSOA code"].dropna())
codes_2011 = set(samhi_lookup["LSOA11CD"])
codes_2021 = set(study["LSOA_Code"])

print("Sample file:", crime_path.name)
print("Unique crime LSOAs:", len(codes))
print("Codes matching 2011 lookup:", len(codes & codes_2011))
print("Codes matching 2021 study area:", len(codes & codes_2021))
print("Codes absent from 2011 lookup:", len(codes - codes_2011))