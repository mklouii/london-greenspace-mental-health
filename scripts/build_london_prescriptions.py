
"""Map GP practice prescribing to London 2021 LSOAs."""

from pathlib import Path

import pandas as pd

from london_greenspace.cleaning.prescriptions import normalise_postcodes

INPUT_PATH = Path(
    "data/processed/prescriptions_monthly_2024_2025.csv"
)

LOOKUP_PATH = Path(
    "data/processed/london_postcode_lsoa_2021.csv"
)

OUTPUT_PATH = Path(
    "data/processed/london_prescriptions_monthly_2024_2025.csv"
)

AUDIT_PATH = Path(
    "data/processed/london_prescriptions_mapping_audit.csv"
)


def main() -> None:
    """Map practice postcodes and audit geographical coverage."""

    prescriptions = pd.read_csv(
        INPUT_PATH,
        dtype={
            "month": "string",
            "PRACTICE_CODE": "string",
            "POSTCODE": "string",
        },
    )

    lookup = pd.read_csv(
        LOOKUP_PATH,
        dtype={
            "pcds": "string",
            "lsoa21": "string",
            "doterm": "string",
        },
    )

    # Standardise postcodes before matching.
    prescriptions["postcode_key"] = normalise_postcodes(
        prescriptions["POSTCODE"]
    )

    lookup["postcode_key"] = normalise_postcodes(
        lookup["pcds"]
    )

    # Ensure each postcode maps to at most one LSOA.
    if lookup["postcode_key"].duplicated().any():
        raise ValueError("Duplicate postcodes in London lookup.")

    # Match GP practice postcodes to London LSOAs.
    mapped = prescriptions.merge(
        lookup[["postcode_key", "lsoa21", "doterm"]],
        on="postcode_key",
        how="left",
        validate="many_to_one",
    )

    if len(mapped) != len(prescriptions):
        raise ValueError(
            "Mapping changed the prescribing row count."
        )

    # Identify matched and unmatched records.
    has_postcode = mapped["postcode_key"].ne("")
    in_london = mapped["lsoa21"].notna()

    # Identify postcodes terminated before April 2024.
    mapped["termination_date"] = pd.to_datetime(
        mapped["doterm"],
        format="%Y%m",
        errors="coerce",
    )

    mapped["terminated_before_period"] = (
        mapped["termination_date"]
        < pd.Timestamp("2024-04-01")
    )

    # Create geographical matching audit.
    audit = pd.DataFrame(
        [
            {
                "category": "matched_london",
                "rows": int(in_london.sum()),
                "total_items": int(
                    mapped.loc[
                        in_london,
                        "total_items",
                    ].sum()
                ),
            },
            {
                "category": "missing_postcode",
                "rows": int((~has_postcode).sum()),
                "total_items": int(
                    mapped.loc[
                        ~has_postcode,
                        "total_items",
                    ].sum()
                ),
            },
            {
                "category": "outside_london_or_unmatched",
                "rows": int(
                    (has_postcode & ~in_london).sum()
                ),
                "total_items": int(
                    mapped.loc[
                        has_postcode & ~in_london,
                        "total_items",
                    ].sum()
                ),
            },
            {
                "category": "terminated_before_202404",
                "rows": int(
                    (
                        in_london
                        & mapped["terminated_before_period"]
                    ).sum()
                ),
                "total_items": int(
                    mapped.loc[
                        in_london
                        & mapped["terminated_before_period"],
                        "total_items",
                    ].sum()
                ),
            },
        ]
    )

    # Retain London practice-level prescribing records.
    london = mapped.loc[
        in_london,
        [
            "month",
            "PRACTICE_CODE",
            "POSTCODE",
            "lsoa21",
            "total_items",
            "terminated_before_period",
        ],
    ].copy()

    # Save outputs.
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    london.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    audit.to_csv(
        AUDIT_PATH,
        index=False,
    )

    # Print summary.
    print(
        "London prescribing rows:",
        len(london),
    )

    print(
        "London prescription items:",
        int(london["total_items"].sum()),
    )

    print(
        "London LSOAs represented:",
        london["lsoa21"].nunique(),
    )

    print()
    print(audit.to_string(index=False))
    print()

    print("Saved:", OUTPUT_PATH)
    print("Saved:", AUDIT_PATH)


if __name__ == "__main__":
    main()
