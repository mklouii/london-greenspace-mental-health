
"""Combine and audit monthly NHSBSA prescribing summaries."""

from pathlib import Path

import pandas as pd

INPUT_DIR = Path("data/processed")
MONTHS = (
    [f"2024{month:02d}" for month in range(4, 13)]
    + [f"2025{month:02d}" for month in range(1, 5)]
)

OUTPUT_PATH = INPUT_DIR / "prescriptions_monthly_2024_2025.csv"
AUDIT_PATH = INPUT_DIR / "prescriptions_monthly_audit.csv"


def main() -> None:
    """Combine validated monthly files and create an audit summary."""

    monthly_frames = []
    audit_rows = []

    for month in MONTHS:
        path = INPUT_DIR / f"prescriptions_{month}.csv"

        if not path.is_file():
            raise FileNotFoundError(f"Missing monthly file: {path}")

        df = pd.read_csv(
            path,
            dtype={
                "PRACTICE_CODE": "string",
                "POSTCODE": "string",
            },
            keep_default_na=False,
        )

        required_columns = {
            "PRACTICE_CODE",
            "POSTCODE",
            "total_items",
        }

        if not required_columns.issubset(df.columns):
            raise ValueError(f"Missing columns in {path}")

        if df.empty:
            raise ValueError(f"Empty monthly file: {path}")

        if df.duplicated(
            subset=["PRACTICE_CODE", "POSTCODE"]
        ).any():
            raise ValueError(f"Duplicate practice/postcode rows: {path}")

        df["total_items"] = pd.to_numeric(
            df["total_items"],
            errors="raise",
        )

        if df["total_items"].isna().any():
            raise ValueError(f"Missing prescribing totals: {path}")

        if (df["total_items"] < 0).any():
            raise ValueError(f"Negative prescribing totals: {path}")

        df["month"] = month

        missing_postcodes = (
            df["POSTCODE"].str.strip() == ""
        ).sum()

        audit_rows.append(
            {
                "month": month,
                "practice_postcode_rows": len(df),
                "missing_postcode_rows": int(missing_postcodes),
                "total_items": int(df["total_items"].sum()),
            }
        )

        monthly_frames.append(df)

    combined = pd.concat(monthly_frames, ignore_index=True)
    audit = pd.DataFrame(audit_rows)

    if len(combined) != audit["practice_postcode_rows"].sum():
        raise ValueError("Combined row counts do not reconcile.")

    if int(combined["total_items"].sum()) != int(
        audit["total_items"].sum()
    ):
        raise ValueError("Combined prescribing totals do not reconcile.")

    combined = combined[
        ["month", "PRACTICE_CODE", "POSTCODE", "total_items"]
    ]

    combined.to_csv(OUTPUT_PATH, index=False)
    audit.to_csv(AUDIT_PATH, index=False)

    print("Months combined:", len(audit))
    print("Combined rows:", len(combined))
    print("Total prescription items:", int(combined["total_items"].sum()))
    print("Missing postcode rows:", int(audit["missing_postcode_rows"].sum()))
    print("Saved:", OUTPUT_PATH)
    print("Saved:", AUDIT_PATH)


if __name__ == "__main__":
    main()
