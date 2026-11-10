import pandas as pd
import pytest

from london_greenspace.cleaning.census import (
    extract_lsoa_codes,
    load_nomis_csv,
    reconcile_merton,
    reconcile_partial_merton,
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




def test_load_nomis_csv(tmp_path):
    csv_file = tmp_path / "age.csv"

    csv_file.write_text(
        '"TS007A - Age by five-year age bands"\n'
        '"Date :","2021"\n'
        "\n"
        '"2021 super output area - lower layer","Total"\n'
        '"E01000027 : Example LSOA",2083\n'
        '"E01000028 : Another LSOA",1816\n'
    )

    result = load_nomis_csv(csv_file)

    assert len(result) == 2
    assert result["LSOA_Code"].tolist() == [
        "E01000027",
        "E01000028",
    ]

def test_load_nomis_csv_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_nomis_csv(tmp_path / "missing.csv")

def test_reconcile_merton_adds_missing_lsoas():
    london = pd.DataFrame({
        "LSOA_Code": ["E01000027", "E01000028"],
        "Population": [2000, 2100],
    })

    merton = pd.DataFrame({
        "LSOA_Code": ["E01000028", "E01003301"],
        "Population": [2100, 1800],
    })

    result = reconcile_merton(london, merton)

    assert len(result) == 3
    assert result["LSOA_Code"].is_unique
    assert result.loc[
        result["LSOA_Code"] == "E01003301", "Population"
    ].iloc[0] == 1800


def test_reconcile_merton_does_not_duplicate_existing_lsoas():
    london = pd.DataFrame({
        "LSOA_Code": ["E01000027", "E01000028"],
        "Population": [2000, 2100],
    })

    merton = pd.DataFrame({
        "LSOA_Code": ["E01000028"],
        "Population": [2100],
    })

    result = reconcile_merton(london, merton)

    assert len(result) == 2
    assert result["LSOA_Code"].is_unique


def test_reconcile_merton_rejects_mismatched_columns():
    london = pd.DataFrame({
        "LSOA_Code": ["E01000027"],
        "Population": [2000],
    })

    merton = pd.DataFrame({
        "LSOA_Code": ["E01003301"],
        "Residents": [1800],
    })

    with pytest.raises(ValueError, match="different columns"):
        reconcile_merton(london, merton)

def test_partial_reconciliation_preserves_missing_columns():
    london = pd.DataFrame({
        "LSOA_Code": ["E01000027"],
        "White": [1200],
        "White_Irish": [50],
    })

    merton = pd.DataFrame({
        "LSOA_Code": ["E01003472"],
        "White": [1100],
    })

    result = reconcile_partial_merton(london, merton)

    assert len(result) == 2
    assert result["LSOA_Code"].is_unique

    merton_row = result.loc[
        result["LSOA_Code"] == "E01003472"
    ].iloc[0]

    assert merton_row["White"] == 1100
    assert pd.isna(merton_row["White_Irish"])


def test_partial_reconciliation_rejects_unexpected_columns():
    london = pd.DataFrame({
        "LSOA_Code": ["E01000027"],
        "White": [1200],
    })

    merton = pd.DataFrame({
        "LSOA_Code": ["E01003472"],
        "Unknown_Category": [100],
    })

    with pytest.raises(ValueError, match="Unexpected Merton columns"):
        reconcile_partial_merton(london, merton)