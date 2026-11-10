import pandas as pd
import pytest

from london_greenspace.validation import assert_unique_lsoa


def test_unique_lsoa_passes():
    assert_unique_lsoa(pd.DataFrame({"LSOA21CD": ["E01000001", "E01000002"]}))


def test_duplicate_lsoa_fails():
    with pytest.raises(ValueError, match="Duplicate"):
        assert_unique_lsoa(pd.DataFrame({"LSOA21CD": ["E01000001", "E01000001"]}))
