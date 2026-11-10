from pathlib import Path

import pandas as pd

lookup_path = next(
    Path("data/raw/lookups").glob("*Exact_Fit_Lookup*V3*.csv")
)

lookup = pd.read_csv(lookup_path)

london = lookup.loc[
    lookup["LAD22CD"].str.startswith("E09")
    & lookup["LAD22NM"].ne("City of London")
]

print("Unique 2021 LSOAs:", london["LSOA21CD"].nunique())
print("Change categories:")
print(
    london.groupby("LSOA21CD")["CHGIND"]
    .first()
    .value_counts()
    .sort_index()
)