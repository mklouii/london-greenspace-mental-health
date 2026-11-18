"""Explore greenspace–SAMHI associations and deprivation patterns."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = (
    PROJECT_ROOT / "data/processed/analysis_features_2021.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs/eda"

TARGET = "SAMHI_2021"

EXPOSURES = {
    "nearest_public_park_access_m": "Nearest public park entrance (m)",
    "public_park_pct": "Public park coverage (%)",
}

GROUP_LABELS = [
    "Lower income deprivation",
    "Middle income deprivation",
    "Higher income deprivation",
]


def binned_summary(
    frame: pd.DataFrame,
    exposure: str,
) -> pd.DataFrame:
    """Summarise exposure quantiles, allowing fewer bins for tied values."""
    work = frame[[exposure, TARGET]].copy()

    work["exposure_bin"] = pd.qcut(
        work[exposure],
        q=10,
        duplicates="drop",
    )

    return (
        work.groupby("exposure_bin", observed=True)
        .agg(
            n=(TARGET, "size"),
            exposure_median=(exposure, "median"),
            samhi_median=(TARGET, "median"),
            samhi_q25=(TARGET, lambda values: values.quantile(0.25)),
            samhi_q75=(TARGET, lambda values: values.quantile(0.75)),
        )
        .reset_index()
    )


def main() -> None:
    data = pd.read_csv(INPUT_PATH)

    sample = data.loc[
        data[TARGET].notna(),
        [
            "LSOA_Code",
            TARGET,
            "Income_Deprivation",
            *EXPOSURES,
        ],
    ].copy()

    numeric_columns = [TARGET, "Income_Deprivation", *EXPOSURES]

    if not np.isfinite(sample[numeric_columns].to_numpy()).all():
        raise ValueError("Required EDA variables contain missing/infinite values.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Groups describe relative deprivation within this sample.
    # They are not official national deprivation categories.
    groups, edges = pd.qcut(
        sample["Income_Deprivation"],
        q=3,
        labels=GROUP_LABELS,
        retbins=True,
    )
    sample["deprivation_group"] = groups

    print(f"Observed-target sample: {len(sample):,}")

    print("\nINCOME-DEPRIVATION GROUP BOUNDARIES")
    print([round(value, 4) for value in edges])

    print("\nGROUP SIZES")
    print(
        sample["deprivation_group"]
        .value_counts(sort=False)
        .to_string()
    )

    # Rank correlations describe monotonic associations.
    # Ranking first avoids adding a SciPy dependency here.
    correlation_records = []
    subsets = [("All observed areas", sample)]

    subsets.extend(
        (
            label,
            sample.loc[sample["deprivation_group"] == label],
        )
        for label in GROUP_LABELS
    )

    for group_name, subset in subsets:
        for exposure in EXPOSURES:
            rho = subset[exposure].rank().corr(
                subset[TARGET].rank()
            )

            correlation_records.append(
                {
                    "group": group_name,
                    "exposure": exposure,
                    "n": len(subset),
                    "spearman_rho": rho,
                }
            )

    correlations = pd.DataFrame(correlation_records)

    print("\nDESCRIPTIVE SPEARMAN CORRELATIONS")
    print(correlations.round(3).to_string(index=False))

    correlations.to_csv(
        OUTPUT_DIR / "greenspace_samhi_correlations.csv",
        index=False,
    )

    # Panel 1: every observation is retained, including the extreme SAMHI.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    overall_summaries = []

    for ax, (exposure, label) in zip(axes, EXPOSURES.items()):
        ax.scatter(
            sample[exposure],
            sample[TARGET],
            s=8,
            alpha=0.15,
            color="#287D75",
            rasterized=True,
        )

        summary = binned_summary(sample, exposure)

        ax.plot(
            summary["exposure_median"],
            summary["samhi_median"],
            color="#B34824",
            marker="o",
            linewidth=2,
            label="Median within exposure bins",
        )

        ax.set_xlabel(label)
        ax.set_ylabel("SAMHI 2021 (higher = poorer mental health)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)

        overall_summaries.append(
            summary.assign(exposure=exposure)
        )

    fig.suptitle(
        "Unadjusted greenspace–SAMHI relationships"
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "greenspace_samhi_scatter.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.concat(
        overall_summaries,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "greenspace_samhi_bins.csv",
        index=False,
    )

    # Panel 2: descriptive patterns within deprivation thirds.
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    colours = ["#287D75", "#C17E18", "#86539A"]
    grouped_summaries = []

    for ax, (exposure, label) in zip(axes, EXPOSURES.items()):
        for group_name, colour in zip(GROUP_LABELS, colours):
            subset = sample.loc[
                sample["deprivation_group"] == group_name
            ]

            summary = binned_summary(subset, exposure)

            ax.plot(
                summary["exposure_median"],
                summary["samhi_median"],
                marker="o",
                color=colour,
                label=group_name,
            )

            grouped_summaries.append(
                summary.assign(
                    exposure=exposure,
                    deprivation_group=group_name,
                )
            )

        ax.set_xlabel(label)
        ax.set_ylabel("Median SAMHI 2021")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8)

    fig.suptitle(
        "Greenspace–SAMHI patterns within income-deprivation thirds"
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "greenspace_samhi_by_deprivation.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    pd.concat(
        grouped_summaries,
        ignore_index=True,
    ).to_csv(
        OUTPUT_DIR / "greenspace_samhi_bins_by_deprivation.csv",
        index=False,
    )

    zero_coverage = sample["public_park_pct"].eq(0)

    print(
        "\nNeighbourhoods with zero mapped park coverage: "
        f"{zero_coverage.sum():,} ({zero_coverage.mean():.1%})"
    )
    print(
        "Coverage quantile bins may be fewer than ten because "
        "many neighbourhoods share zero coverage."
    )
    print(f"\nSaved figures and tables to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()