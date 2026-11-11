import pandas as pd

from london_greenspace.cleaning.crime import clean_monthly_crime


def test_clean_monthly_crime():
    df = pd.DataFrame(
        {
            "Month": ["2025-04"] * 4,
            "LSOA code": [
                "E01000001",
                "E01000001",
                "E01000002",
                None,
            ],
            "Crime type": [
                "Burglary",
                "Vehicle crime",
                "Robbery",
                "Other theft",
            ],
        }
    )

    result = clean_monthly_crime(df)

    assert result["Crime_Count"].sum() == 3
    assert len(result) == 2
    assert result.loc[
        result["Source_LSOA_Code"] == "E01000001",
        "Crime_Count",
    ].iloc[0] == 2