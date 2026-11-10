import pandas as pd
import pytest

from london_greenspace.cleaning.lookups import clean_lsoa_lookup


def test_clean_lsoa_lookup_removes_consistent_duplicates():
    df = pd.DataFrame(
        {
            "LSOA21CD": ["E01000006", "E01000006", "E01031349"],
            "LSOA21NM": ["Area A", "Area A", "Area B"],
            "LAD22CD": ["E09000002", "E09000002", "E07000223"],
            "LAD22NM": ["Barking and Dagenham", "Barking and Dagenham", "Adur"],
        }
    )

    result = clean_lsoa_lookup(df)

    assert len(result) == 1
    assert result.iloc[0]["LSOA_Code"] == "E01000006"


def test_clean_lsoa_lookup_rejects_conflicts():
    df = pd.DataFrame(
        {
            "LSOA21CD": ["E01000006", "E01000006"],
            "LSOA21NM": ["Area A", "Area A"],
            "LAD22CD": ["E09000002", "E09000003"],
            "LAD22NM": ["Barking and Dagenham", "Barnet"],
        }
    )

    with pytest.raises(ValueError, match="Conflicting mappings"):
        clean_lsoa_lookup(df)

from pathlib import Path


def test_lookup_matches_census_geography():
    raw_path = Path("data/raw/lookups/LSOA to LAD Lookup.csv")
    census_path = Path("data/processed/census_2021.csv")

    if not raw_path.exists() or not census_path.exists():
        pytest.skip("Local Census or lookup data unavailable")

    raw = pd.read_csv(raw_path)
    census = pd.read_csv(census_path)

    lookup = clean_lsoa_lookup(raw)
    lookup = lookup.loc[lookup["LAD_Code"] != "E09000001"]

    assert lookup["LSOA_Code"].is_unique
    assert set(lookup["LSOA_Code"]) == set(census["LSOA_Code"])