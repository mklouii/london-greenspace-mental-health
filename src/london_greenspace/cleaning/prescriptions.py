import pandas as pd

"""Utilities for retrieving NHSBSA prescribing data."""


def build_prescribing_sql(resource_id: str) -> str:
    """Build a practice-level mental-health prescribing query."""

    if not resource_id.startswith("EPD_"):
        raise ValueError("Expected an EPD monthly resource name.")

    return f"""
        SELECT
            PRACTICE_CODE,
            POSTCODE,
            SUM(SAFE_CAST(ITEMS AS INT64)) AS total_items
        FROM `{resource_id}`
        WHERE (
            BNF_CODE LIKE '0401%'
            OR BNF_CODE LIKE '0403%'
        )
        GROUP BY
            PRACTICE_CODE,
            POSTCODE
    """


def build_prescribing_validation_sql(resource_id: str) -> str:
    """Build an independent prescribing total validation query."""

    if not resource_id.startswith("EPD_"):
        raise ValueError("Expected an EPD monthly resource name.")

    return f"""
        SELECT
            COUNT(*) AS matching_records,
            COUNT(DISTINCT PRACTICE_CODE) AS practice_count,
            COUNTIF(
                SAFE_CAST(ITEMS AS INT64) IS NULL
            ) AS invalid_items_records,
            SUM(SAFE_CAST(ITEMS AS INT64)) AS total_items
        FROM `{resource_id}`
        WHERE (
            BNF_CODE LIKE '0401%'
            OR BNF_CODE LIKE '0403%'
        )
    """


def extract_records(response_data: dict) -> list[dict]:
    """Extract records from the NHSBSA nested SQL response."""

    if response_data.get("success") is not True:
        raise ValueError("NHSBSA API request was unsuccessful.")

    outer_result = response_data.get("result")

    if not isinstance(outer_result, dict):
        raise TypeError("Unexpected NHSBSA response structure.")

    if str(outer_result.get("success")).lower() != "true":
        raise ValueError("Nested NHSBSA API request was unsuccessful.")

    inner_result = outer_result.get("result")

    if not isinstance(inner_result, dict):
        raise TypeError("Missing nested NHSBSA result.")

    records = inner_result.get("records")

    if not isinstance(records, list):
        raise TypeError("NHSBSA response does not contain records.")

    return records


def normalise_postcodes(values: pd.Series) -> pd.Series:
    """Standardise UK postcodes for consistent matching."""
    return (
        values.fillna("")
        .astype("string")
        .str.upper()
        .str.replace(" ", "", regex=False)
        .str.strip()
    )
