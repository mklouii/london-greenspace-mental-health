import pandas as pd

crime = pd.read_csv(
    "data/processed/crime_monthly_2022_2025.csv"
)

audit = pd.read_csv(
    "data/processed/crime_processing_audit.csv"
)

print("Crime rows:", len(crime))
print("Unique months:", crime["Month"].nunique())
print("Unique LSOAs:", crime["LSOA_Code"].nunique())
print("Duplicate month-LSOA rows:", crime.duplicated(
    ["Month", "LSOA_Code"]
).sum())

print("\nMissing values:")
print(crime.isna().sum())

print("\nNegative crime counts:", (crime["Crime_Count"] < 0).sum())

print("\nAudit totals:")
print(
    audit[
        [
            "Total_Records",
            "Missing_Coordinates",
            "Unmatched_Locations",
            "Assigned_Records",
        ]
    ].sum()
)

print("\nAudit reconciles:", (
    audit["Total_Records"]
    == (
        audit["Missing_Coordinates"]
        + audit["Unmatched_Locations"]
        + audit["Assigned_Records"]
    )
).all())

print(
    "Crime totals match audit:",
    crime["Crime_Count"].sum()
    == audit["Assigned_Records"].sum(),
)

print("\nAssigned records by force:")
print(audit.groupby("Force")["Assigned_Records"].sum())