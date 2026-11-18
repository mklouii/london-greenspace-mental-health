"""Audit SAMHI years, geography and processed target values."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    raw = pd.read_csv(RAW_DIR / "samhi" / "SAMHI Dataset.csv")
    study = pd.read_csv(PROCESSED_DIR / "lsoa_lookup_2021.csv")
    processed = pd.read_csv(PROCESSED_DIR / "samhi_2021.csv")

    lookup_paths = list(
        (RAW_DIR / "lookups").glob("*Exact_Fit_Lookup*.csv")
    )

    if len(lookup_paths) != 1:
        raise ValueError(
            f"Expected one exact-fit lookup, found {len(lookup_paths)}."
        )

    lookup = pd.read_csv(lookup_paths[0])

    # Check the identifiers before joining any datasets.
    for name, frame, key in [
        ("Raw SAMHI", raw, "lsoa11"),
        ("Study lookup", study, "LSOA_Code"),
        ("Processed SAMHI", processed, "LSOA_Code"),
    ]:
        if frame[key].isna().any():
            raise ValueError(f"{name} contains missing identifiers.")

        if frame[key].duplicated().any():
            raise ValueError(f"{name} contains duplicate identifiers.")

    if set(processed["LSOA_Code"]) != set(study["LSOA_Code"]):
        raise ValueError("Processed SAMHI and study LSOA codes differ.")

    # Show which annual outcomes are available in the raw dataset.
    annual_columns = sorted(
        column
        for column in raw.columns
        if column.startswith("samhi_index.")
    )

    print("AVAILABLE SAMHI YEARS")
    for column in annual_columns:
        year = column.rsplit(".", maxsplit=1)[-1]
        print(f"{year}: {raw[column].notna().sum():,} observations")

    # Restrict the geographic lookup to the London study area.
    mapping = lookup.loc[
        lookup["LSOA21CD"].isin(study["LSOA_Code"]),
        ["LSOA11CD", "LSOA21CD", "CHGIND"],
    ].drop_duplicates()

    categories = mapping[["LSOA21CD", "CHGIND"]].drop_duplicates()

    if categories["LSOA21CD"].duplicated().any():
        raise ValueError("An LSOA has conflicting boundary-change categories.")

    if set(categories["LSOA21CD"]) != set(study["LSOA_Code"]):
        raise ValueError("The boundary lookup does not cover the study area.")

    # Direct comparison is restricted to unchanged boundaries.
    unchanged = mapping.loc[mapping["CHGIND"] == "U"].copy()

    if unchanged[["LSOA11CD", "LSOA21CD"]].isna().any().any():
        raise ValueError("Unchanged-boundary mapping contains missing codes.")

    if (
        unchanged["LSOA11CD"].duplicated().any()
        or unchanged["LSOA21CD"].duplicated().any()
    ):
        raise ValueError("Unchanged-boundary mapping is not one-to-one.")

    source = unchanged.merge(
        raw[
            [
                "lsoa11",
                "samhi_index.2021",
                "samhi_dec.2021",
                "samhi_index.2022",
            ]
        ],
        left_on="LSOA11CD",
        right_on="lsoa11",
        how="left",
        validate="one_to_one",
    )

    source_columns = [
        "samhi_index.2021",
        "samhi_dec.2021",
        "samhi_index.2022",
    ]

    if source[source_columns].isna().any().any():
        raise ValueError("An unchanged London LSOA lacks a source value.")

    audit = study[["LSOA_Code", "LAD_Name"]].merge(
        categories,
        left_on="LSOA_Code",
        right_on="LSOA21CD",
        how="left",
        validate="one_to_one",
    )

    audit = audit.merge(
        processed.rename(columns={"CHGIND": "processed_CHGIND"}),
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if not audit["CHGIND"].eq(audit["processed_CHGIND"]).all():
        raise ValueError("Processed boundary categories differ from the lookup.")

    is_unchanged = audit["CHGIND"].eq("U")

    # The existing pipeline assigns targets only to unchanged areas.
    for column in ["SAMHI_2021", "SAMHI_Decile_2021"]:
        if audit.loc[is_unchanged, column].isna().any():
            raise ValueError(f"An unchanged LSOA lacks {column}.")

        if audit.loc[~is_unchanged, column].notna().any():
            raise ValueError(
                f"A changed-boundary LSOA unexpectedly has {column}."
            )

    comparison = source.merge(
        processed,
        left_on="LSOA21CD",
        right_on="LSOA_Code",
        how="left",
        validate="one_to_one",
        suffixes=("_lookup", "_processed"),
    )

    scores_match = np.isclose(
        comparison["SAMHI_2021"],
        comparison["samhi_index.2021"],
        rtol=0,
        atol=1e-10,
    )

    deciles_match = comparison["SAMHI_Decile_2021"].eq(
        comparison["samhi_dec.2021"]
    )

    if not scores_match.all() or not deciles_match.all():
        raise ValueError("Processed 2021 targets differ from the raw source.")

    print("\nLONDON TARGET COVERAGE")
    print(f"Total study LSOAs: {len(audit):,}")
    print(f"Observed targets: {audit['SAMHI_2021'].notna().sum():,}")
    print(f"Missing targets: {audit['SAMHI_2021'].isna().sum():,}")
    print(f"Observed percentage: {audit['SAMHI_2021'].notna().mean():.1%}")

    print("\nBOUNDARY-CHANGE CATEGORIES")
    print(audit["CHGIND"].value_counts().sort_index().to_string())

    audit["missing_target"] = audit["SAMHI_2021"].isna()

    borough_summary = (
        audit.groupby("LAD_Name")
        .agg(
            total_lsoas=("LSOA_Code", "size"),
            missing_targets=("missing_target", "sum"),
        )
    )

    borough_summary["missing_pct"] = (
        100
        * borough_summary["missing_targets"]
        / borough_summary["total_lsoas"]
    ).round(1)

    print("\nTARGET EXCLUSIONS BY BOROUGH")
    print(
        borough_summary.sort_values(
            "missing_pct",
            ascending=False,
        ).to_string()
    )

    print("\n2021 AND 2022 ON THE SAME UNCHANGED AREAS")
    print(
        source[["samhi_index.2021", "samhi_index.2022"]]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nPASS: processed 2021 scores and deciles match the raw source.")
    print("PASS: target availability follows the unchanged-boundary rule.")


if __name__ == "__main__":
    main()