"""Tests for LSOA greenspace coverage calculations."""

import geopandas as gpd
import pytest
from shapely.geometry import box

from london_greenspace.cleaning.greenspace import (
    calculate_accessibility,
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

def make_access_points() -> gpd.GeoDataFrame:
    """Create synthetic entrances with different access types."""
    from shapely.geometry import Point

    return gpd.GeoDataFrame(
        {
            "id": ["ACCESS_1", "ACCESS_2", "ACCESS_3"],
            "accessType": [
                "Pedestrian",
                "Motor Vehicle And Pedestrian",
                "Motor Vehicle",
            ],
            "refToGSite": ["SITE_1", "SITE_2", "SITE_3"],
        },
        geometry=[
            Point(8, 5),
            Point(18, 5),
            Point(5, 5),
        ],
        crs="EPSG:27700",
    )


def make_sites() -> gpd.GeoDataFrame:
    """Create greenspace sites with different classifications."""
    return gpd.GeoDataFrame(
        {
            "id": ["SITE_1", "SITE_2", "SITE_3"],
            "function": [
                "Public Park Or Garden",
                "Playing Field",
                "Golf Course",
            ],
        },
        geometry=[
            box(7, 4, 9, 6),
            box(17, 4, 19, 6),
            box(4, 4, 6, 6),
        ],
        crs="EPSG:27700",
    )


def test_accessibility_calculates_nearest_distances() -> None:
    """Distances must use the nearest qualifying entrance."""
    result = calculate_accessibility(
        make_lsoas(),
        make_access_points(),
        make_sites(),
    ).set_index("LSOA_Code")

    # LSOA_A representative point is (5, 5).
    assert result.loc["LSOA_A", "nearest_greenspace_access_m"] == pytest.approx(3)
    assert result.loc["LSOA_A", "nearest_public_park_access_m"] == pytest.approx(3)

    # LSOA_B representative point is (15, 5).
    assert result.loc["LSOA_B", "nearest_greenspace_access_m"] == pytest.approx(3)
    assert result.loc["LSOA_B", "nearest_public_park_access_m"] == pytest.approx(7)


def test_motor_vehicle_only_access_is_excluded() -> None:
    """A motor-vehicle-only entrance must not count as pedestrian access."""
    result = calculate_accessibility(
        make_lsoas(),
        make_access_points(),
        make_sites(),
    ).set_index("LSOA_Code")

    # ACCESS_3 is exactly at LSOA_A's representative point,
    # but is motor-vehicle-only, so the nearest valid distance is 3 m.
    assert result.loc["LSOA_A", "nearest_greenspace_access_m"] == pytest.approx(3)


def test_unmatched_access_site_raises_error() -> None:
    """Every access point must reference a known greenspace site."""
    access = make_access_points()
    access.loc[0, "refToGSite"] = "UNKNOWN_SITE"

    with pytest.raises(ValueError, match="unmatched site references"):
        calculate_accessibility(make_lsoas(), access, make_sites())


def test_accessibility_rejects_wrong_crs() -> None:
    """Distance calculations require British National Grid coordinates."""
    lsoas = make_lsoas().to_crs(epsg=4326)

    with pytest.raises(ValueError, match="EPSG:27700"):
        calculate_accessibility(lsoas, make_access_points(), make_sites())