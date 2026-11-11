from pathlib import Path

import pandas as pd

crime_path = min(
    Path("data/raw/crime").rglob("*metropolitan-street.csv")
)

crime = pd.read_csv(crime_path, usecols=["LSOA code"])

lookup_path = next(
    Path("data/raw/lookups").glob("*Exact_Fit_Lookup*.csv")
)

lookup = pd.read_csv(
    lookup_path,
    usecols=["LSOA11CD", "LSOA21CD"],
)

codes = set(crime["LSOA code"].dropna())
codes_2011 = set(lookup["LSOA11CD"].dropna())
codes_2021 = set(lookup["LSOA21CD"].dropna())

only_2011 = codes_2011 - codes_2021
only_2021 = codes_2021 - codes_2011

print("Sample:", crime_path.name)
print("Crime codes unique to 2011 geography:", len(codes & only_2011))
print("Crime codes unique to 2021 geography:", len(codes & only_2021))
print("Crime codes matching neither:", len(codes - codes_2011 - codes_2021))

print("\nExamples unique to 2011:")
print(sorted(codes & only_2011)[:10])

print("\nExamples unique to 2021:")
print(sorted(codes & only_2021)[:10])