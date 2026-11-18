"""Summarise the analysis sample and plot key distributions."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data/processed/analysis_features_2021.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs/eda"

VARIABLES = {
    "SAMHI_2021": "SAMHI 2021 (higher = poorer mental health)",
    "Income_Deprivation": "Income deprivation score",
    "population_density_per_km2": "Population density (people/km²)",
    "public_park_pct": "Public park coverage (%)",
    "nearest_public_park_access_m": "Nearest public park entrance (m)",
    "higher_education_share": "Higher education share",
}


def main() -> None:
    data = pd.read_csv(INPUT_PATH)

    if (
        len(data) != 4988
        or data["LSOA_Code"].isna().any()
        or data["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid analysis-table coverage.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Derive membership from the actual outcome rather than a saved flag.
    observed = data["SAMHI_2021"].notna()
    sample = data.loc[observed].copy()

    print("SAMPLE")
    print(f"All study neighbourhoods: {len(data):,}")
    print(f"Observed-target sample: {len(sample):,}")
    print(f"Excluded without target: {(~observed).sum():,}")

    summary = sample[list(VARIABLES)].describe(
        percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]
    ).T

    print("\nOBSERVED-TARGET SAMPLE SUMMARY")
    print(summary.round(3).to_string())

    summary.to_csv(OUTPUT_DIR / "sample_descriptive_statistics.csv")

    # These measurements are available for both groups.
    comparison_variables = [
        "population_density_per_km2",
        "public_park_pct",
        "nearest_public_park_access_m",
        "higher_education_share",
        "rented_household_share",
        "age_15_29_share",
        "age_65_plus_share",
    ]

    comparison_data = data[comparison_variables].copy()
    comparison_data["sample_group"] = observed.map(
        {True: "Observed target", False: "Missing target"}
    )

    comparison = comparison_data.groupby("sample_group").agg(
        ["count", "median", "mean"]
    ).T

    print("\nINCLUDED VERSUS EXCLUDED NEIGHBOURHOODS")
    print(comparison.round(3).to_string())

    comparison.to_csv(OUTPUT_DIR / "sample_inclusion_comparison.csv")

    boroughs = (
        data[["LSOA_Code", "LAD_Name"]].copy().assign(
            observed_target=observed)
        .groupby("LAD_Name")
        .agg(
            total_lsoas=("LSOA_Code", "size"),
            observed_targets=("observed_target", "sum"),
        )
    )

    boroughs["excluded_targets"] = (
        boroughs["total_lsoas"] - boroughs["observed_targets"]
    )
    boroughs["excluded_pct"] = (
        100 * boroughs["excluded_targets"] / boroughs["total_lsoas"]
    )

    boroughs.sort_values(
        "excluded_pct",
        ascending=False,
    ).to_csv(OUTPUT_DIR / "sample_coverage_by_borough.csv")

    # Use all observed outcomes, including the Westminster extreme.
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))

    for ax, (column, label) in zip(axes.flat, VARIABLES.items()):
        values = sample[column].dropna()

        ax.hist(
            values,
            bins=40,
            color="#287D75",
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_xlabel(label)
        ax.set_ylabel("Neighbourhood count")
        ax.spines[["top", "right"]].set_visible(False)

        # Display every density value on a readable logarithmic axis.
        if column == "population_density_per_km2":
            ax.clear()
            ax.hist(
                sample["log_population_density"],
                bins=40,
                color="#287D75",
                edgecolor="white",
                linewidth=0.4,
            )
            ax.set_xlabel("log(1 + population density per km²)")
            ax.set_ylabel("Neighbourhood count")
            ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle(
        f"London neighbourhoods with observed SAMHI 2021 (n={len(sample):,})",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(
        OUTPUT_DIR / "sample_distributions.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nSaved tables and distribution plot to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()