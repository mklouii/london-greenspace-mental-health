
"""Build annual GP practice-location prescribing summaries for London."""

from pathlib import Path

import pandas as pd

INPUT_PATH = Path(
    "data/processed/london_prescriptions_monthly_2024_2025.csv"
)

OUTPUT_PATH = Path(
    "data/processed/london_prescriptions_2024_2025_12m.csv"
)

AUDIT_PATH = Path(
    "data/processed/london_prescriptions_2024_2025_12m_audit.csv"
)

EXPECTED_MONTHS = pd.period_range(
    "2024-04",
    "2025-03",
    freq="M",
).strftime("%Y%m").tolist()


def main() -> None:
    """Aggregate 12 months of prescribing by practice-location LSOA."""

    df = pd.read_csv(
        INPUT_PATH,
        dtype={
            "month": "string",
            "PRACTICE_CODE": "string",
            "lsoa21": "string",
        },
    )

    annual = df.loc[df["month"].isin(EXPECTED_MONTHS)].copy()

    observed_months = sorted(annual["month"].dropna().unique())

    if observed_months != EXPECTED_MONTHS:
        raise ValueError(
            "Unexpected annual reporting months: "
            f"{observed_months}"
        )

    if annual["lsoa21"].isna().any():
        raise ValueError("Missing LSOA codes in London data.")

    if annual["total_items"].isna().any():
        raise ValueError("Missing prescription item counts.")

    if (annual["total_items"] < 0).any():
        raise ValueError("Negative prescription item counts.")

    # Summarise prescribing by GP practice-location LSOA.
    summary = (
        annual.groupby("lsoa21", as_index=False)
        .agg(
            prescription_items_12m=("total_items", "sum"),
            practices_12m=("PRACTICE_CODE", "nunique"),
            reporting_months=("month", "nunique"),
        )
        .sort_values("lsoa21")
        .reset_index(drop=True)
    )

    # Reconcile the aggregated totals to the source records.
    source_items = int(annual["total_items"].sum())
    summary_items = int(
        summary["prescription_items_12m"].sum()
    )

    if source_items != summary_items:
        raise ValueError(
            "Annual aggregation does not reconcile."
        )

    audit = (
        annual.groupby("month", as_index=False)
        .agg(
            rows=("total_items", "size"),
            prescription_items=("total_items", "sum"),
            lsoas=("lsoa21", "nunique"),
        )
        .sort_values("month")
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary.to_csv(OUTPUT_PATH, index=False)
    audit.to_csv(AUDIT_PATH, index=False)

    print("Reporting period: April 2024–March 2025")
    print("Months:", len(observed_months))
    print("Source rows:", len(annual))
    print("LSOAs with matched practices:", len(summary))
    print("Prescription items:", source_items)
    print()
    print("Saved:", OUTPUT_PATH)
    print("Saved:", AUDIT_PATH)


if __name__ == "__main__":
    main()
