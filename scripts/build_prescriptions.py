
"""Retrieve and validate NHSBSA monthly prescribing summaries."""

import argparse
from pathlib import Path

import pandas as pd
import requests

from london_greenspace.cleaning.prescriptions import (
    build_prescribing_sql,
    build_prescribing_validation_sql,
    extract_records,
)

API_URL = "https://opendata.nhsbsa.net/api/3/action/datastore_search_sql"


def fetch_records(resource_id: str, sql: str) -> list[dict]:
    """Execute a SQL query against the NHSBSA API."""

    response = requests.get(
        API_URL,
        params={
            "resource_id": resource_id,
            "sql": sql,
        },
        timeout=180,
    )
    response.raise_for_status()

    return extract_records(response.json())


def main() -> None:
    """Download a monthly summary and verify its completeness."""

    parser = argparse.ArgumentParser(
        description="Retrieve NHSBSA monthly prescribing summaries."
    )
    parser.add_argument(
        "month",
        help="Month in YYYYMM format, for example 202404.",
    )
    args = parser.parse_args()

    if (
        len(args.month) != 6
        or not args.month.isdigit()
        or not 1 <= int(args.month[4:]) <= 12
    ):
        parser.error("Month must use a valid YYYYMM format.")

    resource_id = f"EPD_{args.month}"
    output_path = Path(
        f"data/processed/prescriptions_{args.month}.csv"
    )

    print("Retrieving prescribing summaries for:", args.month)

    records = fetch_records(
        resource_id,
        build_prescribing_sql(resource_id),
    )

    df = pd.DataFrame(records)

    if df.empty:
        raise ValueError("No prescribing records were returned.")

    required_columns = {
        "PRACTICE_CODE",
        "POSTCODE",
        "total_items",
    }

    if not required_columns.issubset(df.columns):
        raise ValueError("Missing required prescribing columns.")

    if df.duplicated(
        subset=["PRACTICE_CODE", "POSTCODE"]
    ).any():
        raise ValueError(
            "Duplicate practice/postcode combinations found."
        )

    df["total_items"] = pd.to_numeric(
        df["total_items"],
        errors="raise",
    )

    if df["total_items"].isna().any():
        raise ValueError("Missing prescribing totals found.")

    actual_total = int(df["total_items"].sum())

    print("Retrieving independent validation totals...")

    validation_records = fetch_records(
        resource_id,
        build_prescribing_validation_sql(resource_id),
    )

    if len(validation_records) != 1:
        raise ValueError(
            "Expected exactly one validation summary row."
        )

    validation = validation_records[0]

    expected_total = int(validation["total_items"])
    invalid_items = int(validation["invalid_items_records"])

    print("Month:", args.month)
    print("Practice/postcode rows:", len(df))
    print("Aggregated prescription items:", actual_total)
    print("Independent prescription items:", expected_total)
    print("Invalid item values:", invalid_items)

    if invalid_items != 0:
        raise ValueError(
            "Underlying prescribing data contains invalid ITEMS values."
        )

    if actual_total != expected_total:
        raise ValueError(
            "Prescribing totals do not reconcile. "
            "The API may have returned incomplete results."
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(output_path, index=False)

    print("Validation passed.")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
