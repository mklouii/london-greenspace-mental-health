"""Tests for LSOA greenspace coverage calculations."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from london_greenspace.cleaning.greenspace import (
    calculate_greenspace_coverage,
)


def make_lsoas() -> gpd.GeoDataFrame:
    """Create two synthetic LSOAs, each measuring 100 square metres."""
    return gpd.GeoDataFrame(
        {"LSOA_Code": ["LSOA_A", "LSOA_B"]},
        geometry=[
            box(0, 0, 10, 10),
            box(10, 0, 20, 10),
        ],
        crs="EPSG:27700",
    )


def make_greenspace() -> gpd.GeoDataFrame:
    """Create overlapping greenspace polygons within the first LSOA."""
    return gpd.GeoDataFrame(
        {"function": ["Public Park Or Garden", "Play Space"]},
        geometry=[
            box(0, 0, 5, 10),
            box(2, 0, 7, 10),
        ],
        crs="EPSG:27700",
    )


def test_coverage_does_not_double_count_overlaps() -> None:
    """Overlapping greenspace must be counted only once."""
    result = calculate_greenspace_coverage(
        make_lsoas(),
        make_greenspace(),
    )

    first = result.set_index("LSOA_Code").loc["LSOA_A"]

    assert first["lsoa_area_m2"] == pytest.approx(100)
    assert first["greenspace_area_m2"] == pytest.approx(70)
    assert first["greenspace_pct"] == pytest.approx(70)


def test_lsoa_without_greenspace_has_zero_coverage() -> None:
    """LSOAs without mapped greenspace must remain in the results."""
    result = calculate_greenspace_coverage(
        make_lsoas(),
        make_greenspace(),
    )

    second = result.set_index("LSOA_Code").loc["LSOA_B"]

    assert second["greenspace_area_m2"] == pytest.approx(0)
    assert second["greenspace_pct"] == pytest.approx(0)


def test_mismatched_crs_raises_error() -> None:
    """Different coordinate systems must not be silently mixed."""
    greenspace = make_greenspace().to_crs(epsg=4326)

    with pytest.raises(ValueError, match="CRS must match"):
        calculate_greenspace_coverage(make_lsoas(), greenspace)


def test_duplicate_lsoa_codes_raise_error() -> None:
    """Each LSOA must have a unique identifier."""
    lsoas = make_lsoas()
    lsoas.loc[1, "LSOA_Code"] = "LSOA_A"

    with pytest.raises(ValueError, match="must be unique"):
        calculate_greenspace_coverage(lsoas, make_greenspace())