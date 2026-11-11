
"""Tests for prescribing extraction and postcode normalisation."""

import pandas as pd
import pytest

from london_greenspace.cleaning.prescriptions import (
    build_prescribing_sql,
    build_prescribing_validation_sql,
    extract_records,
    normalise_postcodes,
)


def test_build_prescribing_sql():
    sql = build_prescribing_sql("EPD_202404")

    assert "FROM `EPD_202404`" in sql
    assert "BNF_CODE LIKE '0401%'" in sql
    assert "BNF_CODE LIKE '0403%'" in sql
    assert "SAFE_CAST(ITEMS AS INT64)" in sql
    assert "GROUP BY" in sql


def test_build_prescribing_sql_rejects_invalid_resource():
    with pytest.raises(ValueError):
        build_prescribing_sql("INVALID_RESOURCE")


def test_extract_records():
    response = {
        "success": True,
        "result": {
            "success": "true",
            "result": {
                "records": [
                    {
                        "PRACTICE_CODE": "A12345",
                        "POSTCODE": "SW1A 1AA",
                        "total_items": 100,
                    }
                ]
            },
        },
    }

    records = extract_records(response)

    assert len(records) == 1
    assert records[0]["total_items"] == 100


def test_extract_records_rejects_missing_records():
    response = {
        "success": True,
        "result": {
            "success": "true",
            "result": {},
        },
    }

    with pytest.raises(TypeError):
        extract_records(response)


def test_build_prescribing_validation_sql():
    sql = build_prescribing_validation_sql("EPD_202404")

    assert "FROM `EPD_202404`" in sql
    assert "COUNT(*) AS matching_records" in sql
    assert "COUNT(DISTINCT PRACTICE_CODE)" in sql
    assert "SUM(SAFE_CAST(ITEMS AS INT64))" in sql
    assert "BNF_CODE LIKE '0401%'" in sql
    assert "BNF_CODE LIKE '0403%'" in sql


def test_normalise_postcodes():
    values = pd.Series(
        [
            "sw1a 1aa",
            " SW1A1AA ",
            "wd17 1aa",
        ]
    )

    result = normalise_postcodes(values)

    assert result.tolist() == [
        "SW1A1AA",
        "SW1A1AA",
        "WD171AA",
    ]


def test_normalise_postcodes_handles_missing_values():
    values = pd.Series([None, "", "  "])

    result = normalise_postcodes(values)

    assert result.tolist() == ["", "", ""]


def test_postcode_to_lsoa_mapping():
    """Check postcode matching without using the full dataset."""
    prescriptions = pd.DataFrame(
        {
            "POSTCODE": [
                "sw1a 1aa",
                "WD17 1AA",
                None,
                "ZZ99 9ZZ",
            ],
            "total_items": [100, 50, 25, 10],
        }
    )

    lookup = pd.DataFrame(
        {
            "pcds": ["SW1A 1AA", "WD17 1AA"],
            "lsoa21": ["E01000001", "E01000002"],
        }
    )

    prescriptions["postcode_key"] = normalise_postcodes(
        prescriptions["POSTCODE"]
    )
    lookup["postcode_key"] = normalise_postcodes(
        lookup["pcds"]
    )

    mapped = prescriptions.merge(
        lookup[["postcode_key", "lsoa21"]],
        on="postcode_key",
        how="left",
        validate="many_to_one",
    )

    assert len(mapped) == 4
    assert mapped["lsoa21"].tolist()[:2] == [
        "E01000001",
        "E01000002",
    ]
    assert mapped["lsoa21"].isna().sum() == 2
    assert mapped.loc[
        mapped["lsoa21"].notna(),
        "total_items",
    ].sum() == 150


def test_postcode_termination_dates():
    """Flag postcodes terminated before April 2024."""
    postcodes = pd.DataFrame(
        {
            "doterm": [
                "202303",
                "202403",
                "202404",
                "202501",
                None,
                "",
            ]
        }
    )

    termination_dates = pd.to_datetime(
        postcodes["doterm"],
        format="%Y%m",
        errors="coerce",
    )

    terminated_before_period = (
        termination_dates < pd.Timestamp("2024-04-01")
    )

    assert terminated_before_period.tolist() == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]


def test_annual_prescribing_aggregation():
    """Check annual prescribing totals and practice counts."""
    records = pd.DataFrame(
        {
            "month": [
                "202404",
                "202405",
                "202404",
                "202405",
            ],
            "PRACTICE_CODE": [
                "A12345",
                "A12345",
                "B67890",
                "C11111",
            ],
            "lsoa21": [
                "E01000001",
                "E01000001",
                "E01000001",
                "E01000002",
            ],
            "total_items": [100, 150, 50, 75],
        }
    )

    summary = (
        records.groupby("lsoa21", as_index=False)
        .agg(
            prescription_items_12m=("total_items", "sum"),
            practices_12m=("PRACTICE_CODE", "nunique"),
            reporting_months=("month", "nunique"),
        )
        .sort_values("lsoa21")
        .reset_index(drop=True)
    )

    assert summary["lsoa21"].tolist() == [
        "E01000001",
        "E01000002",
    ]

    assert summary["prescription_items_12m"].tolist() == [
        300,
        75,
    ]

    assert summary["practices_12m"].tolist() == [
        2,
        1,
    ]

    assert summary["reporting_months"].tolist() == [
        2,
        1,
    ]

    assert summary["prescription_items_12m"].sum() == 375
