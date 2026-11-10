import pandas as pd
import pytest

from london_greenspace.cleaning.deprivation import clean_deprivation


def make_imd_data():
    """Create a small sample of raw IMD data for testing."""
    return pd.DataFrame(
        {
            "LSOA code (2011)": ["E01000002", "E01000001"],
            "Index of Multiple Deprivation (IMD) Score": [25.5, 12.3],
            "Income Score (rate)": [0.18, 0.09],
            "Crime Score": [0.7, -0.2],
        }
    )


def test_clean_deprivation():
    result = clean_deprivation(make_imd_data())

    assert len(result) == 2
    assert result["LSOA11_Code"].is_unique
    assert result.iloc[0]["LSOA11_Code"] == "E01000001"
    assert result.iloc[0]["IMD_Score"] == 12.3


def test_rejects_duplicate_lsoa_codes():
    df = make_imd_data()
    df.loc[1, "LSOA code (2011)"] = "E01000002"

    with pytest.raises(ValueError, match="Duplicate"):
        clean_deprivation(df)


def test_rejects_missing_columns():
    df = make_imd_data().drop(columns="Crime Score")

    with pytest.raises(ValueError, match="Missing IMD columns"):
        clean_deprivation(df)


def test_rejects_missing_scores():
    df = make_imd_data()
    df.loc[0, "Income Score (rate)"] = float("nan")

    with pytest.raises(ValueError, match="Missing deprivation scores"):
        clean_deprivation(df)