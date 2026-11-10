import pandas as pd
import pytest

from london_greenspace.cleaning.census import (
    extract_lsoa_codes,
    validate_lsoa_codes,
)


def test_extract_lsoa_codes():
    values = pd.Series([
        "E01000027 : Barking and Dagenham 001A",
        "E01000028 : Barking and Dagenham 001B",
        "Invalid geography",
    ])

    result = extract_lsoa_codes(values)

    assert result.iloc[0] == "E01000027"
    assert result.iloc[1] == "E01000028"
    assert pd.isna(result.iloc[2])


def test_validate_unique_lsoa_codes():
    df = pd.DataFrame({
        "LSOA_Code": ["E01000027", "E01000028"]
    })

    validate_lsoa_codes(df)


def test_reject_duplicate_lsoa_codes():
    df = pd.DataFrame({
        "LSOA_Code": ["E01000027", "E01000027"]
    })

    with pytest.raises(ValueError, match="duplicate"):
        validate_lsoa_codes(df)


def test_reject_missing_lsoa_codes():
    df = pd.DataFrame({
        "LSOA_Code": ["E01000027", None]
    })

    with pytest.raises(ValueError, match="missing"):
        validate_lsoa_codes(df)