import pandas as pd
import pytest

from london_greenspace.cleaning.samhi import clean_samhi


def test_clean_samhi():
    df = pd.DataFrame(
        {
            "lsoa11": ["E01000002", "E01000001"],
            "samhi_index.2021": [1.5, -0.5],
            "samhi_dec.2021": [8, 3],
        }
    )

    result = clean_samhi(df)

    assert len(result) == 2
    assert result["LSOA11_Code"].is_unique
    assert result.iloc[0]["LSOA11_Code"] == "E01000001"
    assert result.iloc[0]["SAMHI_2021"] == -0.5


def test_clean_samhi_rejects_duplicate_codes():
    df = pd.DataFrame(
        {
            "lsoa11": ["E01000001", "E01000001"],
            "samhi_index.2021": [1.0, 2.0],
            "samhi_dec.2021": [5, 6],
        }
    )

    with pytest.raises(ValueError, match="duplicate"):
        clean_samhi(df)

from pathlib import Path


def test_processed_samhi_geographic_coverage():
    path = Path("data/processed/samhi_2021.csv")

    if not path.exists():
        pytest.skip("Processed SAMHI data not available in CI.")

    df = pd.read_csv(path)

    assert len(df) == 4988
    assert df["LSOA_Code"].is_unique

    assert df["CHGIND"].value_counts().to_dict() == {
        "U": 4653,
        "S": 313,
        "M": 22,
    }

    assert df.loc[df["CHGIND"] == "U", "SAMHI_2021"].notna().all()
    assert df.loc[df["CHGIND"] != "U", "SAMHI_2021"].isna().all()