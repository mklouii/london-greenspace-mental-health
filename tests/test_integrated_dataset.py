
"""Tests for the London LSOA integration pipeline."""

import pandas as pd
import pytest

from scripts.build_integrated_dataset import merge_dataset


def test_merge_preserves_all_base_lsoas():
    """A left join must retain every LSOA in the base dataset."""
    base = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001", "E01000002", "E01000003"],
            "SAMHI_2021": [100.0, 110.0, 120.0],
        }
    )

    other = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001", "E01000003"],
            "prescription_items_12m": [500, 800],
        }
    )

    result = merge_dataset(base, other, "prescriptions")

    assert len(result) == 3
    assert result["LSOA_Code"].tolist() == base["LSOA_Code"].tolist()
    assert pd.isna(result.loc[1, "prescription_items_12m"])


def test_merge_rejects_codes_outside_study_area():
    """Unexpected LSOA identifiers must cause an error."""
    base = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001"],
            "SAMHI_2021": [100.0],
        }
    )

    other = pd.DataFrame(
        {
            "LSOA_Code": ["E01099999"],
            "Total_Crimes_12m": [10],
        }
    )

    with pytest.raises(ValueError, match="outside the study area"):
        merge_dataset(base, other, "crime")


def test_merge_rejects_overlapping_columns():
    """A join must not silently create suffixed duplicate columns."""
    base = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001"],
            "IMD_Score": [25.0],
        }
    )

    other = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001"],
            "IMD_Score": [30.0],
        }
    )

    with pytest.raises(ValueError, match="overlapping columns"):
        merge_dataset(base, other, "deprivation")


def test_merge_rejects_duplicate_lsoa_codes():
    """Multiple rows per LSOA must not create duplicate output records."""
    base = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001"],
            "SAMHI_2021": [100.0],
        }
    )

    other = pd.DataFrame(
        {
            "LSOA_Code": ["E01000001", "E01000001"],
            "Total_Crimes_12m": [10, 20],
        }
    )

    with pytest.raises(pd.errors.MergeError):
        merge_dataset(base, other, "crime")
