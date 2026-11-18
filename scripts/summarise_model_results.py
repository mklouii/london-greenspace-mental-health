"""Combine model comparisons and permutation importance across block sizes."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "results"

MODEL_ORDER = [
    "mean",
    "ridge_controls",
    "ridge_greenspace",
    "ridge_buffers",
    "forest_controls",
    "forest_greenspace",
    "forest_buffers",
]

MODEL_LABELS = {
    "mean": "Mean baseline",
    "ridge_controls": "Ridge: controls",
    "ridge_greenspace": "Ridge: controls + within-LSOA parks",
    "ridge_buffers": "Ridge: controls + park buffers",
    "forest_controls": "Forest: controls",
    "forest_greenspace": "Forest: controls + within-LSOA parks",
    "forest_buffers": "Forest: controls + park buffers",
}


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    performance_tables = []
    importance_tables = []
    change_tables = []

    for block_km in [5, 10]:
        folder = MODEL_DIR / f"{block_km}km" / "buffer_comparison"

        performance = pd.read_csv(
            folder / "baseline_pooled_metrics.csv"
        )
        performance["block_km"] = block_km
        performance_tables.append(performance)

        importance = pd.read_csv(
            folder / "permutation" / "permutation_summary.csv"
        )
        importance["block_km"] = block_km
        importance_tables.append(importance)

        changes = pd.read_csv(
            folder / "baseline_greenspace_changes.csv"
        )
        changes["block_km"] = block_km
        change_tables.append(changes)

    performance = pd.concat(performance_tables, ignore_index=True)
    importance = pd.concat(importance_tables, ignore_index=True)
    changes = pd.concat(change_tables, ignore_index=True)

    if performance.duplicated(["block_km", "model"]).any():
        raise ValueError("Duplicate model results.")

    for block_km, group in performance.groupby("block_km"):
        if set(group["model"]) != set(MODEL_ORDER):
            raise ValueError(f"Unexpected model coverage for {block_km} km.")

        if not group["n"].eq(4653).all():
            raise ValueError("Expected the full observed-target sample.")

    performance.to_csv(
        OUTPUT_DIR / "model_performance.csv",
        index=False,
    )
    importance.to_csv(
        OUTPUT_DIR / "permutation_importance.csv",
        index=False,
    )
    changes.to_csv(
        OUTPUT_DIR / "paired_fold_changes.csv",
        index=False,
    )

    comparison = performance.pivot(
        index="model",
        columns="block_km",
        values=["mae", "rmse", "r2"],
    ).reindex(MODEL_ORDER)

    print("POOLED HELD-OUT PERFORMANCE")
    print(comparison.round(4).to_string())

    comparison.to_csv(OUTPUT_DIR / "model_comparison_wide.csv")

    # Paired fold changes show geographic variability.
    # Their spread is not a confidence interval.
    change_summary = (
        changes.groupby(["block_km", "family", "variant"])
        .agg(
            mean_mae_change=("mae_change", "mean"),
            min_mae_change=("mae_change", "min"),
            max_mae_change=("mae_change", "max"),
        )
    )

    change_summary.to_csv(
        OUTPUT_DIR / "greenspace_change_summary.csv"
    )

    print("\nPAIRED MAE CHANGES AFTER ADDING PARK FEATURES")
    print(change_summary.round(5).to_string())

    fig, ax = plt.subplots(figsize=(11, 6))
    positions = list(range(len(MODEL_ORDER)))
    colours = {5: "#287D75", 10: "#B34824"}

    for block_km, offset in [(5, -0.12), (10, 0.12)]:
        group = (
            performance.loc[performance["block_km"].eq(block_km)]
            .set_index("model")
            .reindex(MODEL_ORDER)
        )

        ax.scatter(
            group["mae"],
            [position + offset for position in positions],
            color=colours[block_km],
            label=f"{block_km} km blocks",
            s=50,
        )

    ax.set_yticks(
        positions,
        labels=[MODEL_LABELS[name] for name in MODEL_ORDER],
    )
    ax.invert_yaxis()
    ax.set_xlabel("Pooled held-out MAE (lower is better)")
    ax.set_title("Model performance under two geographic block sizes")
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Use a shared feature order to compare the two runs.
    order = (
        importance.groupby("feature_group")["mean_mae_increase"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(11, 7))

    for block_km, offset in [(5, -0.12), (10, 0.12)]:
        group = (
            importance.loc[importance["block_km"].eq(block_km)]
            .set_index("feature_group")
            .reindex(order)
        )

        ax.scatter(
            group["mean_mae_increase"],
            [position + offset for position in range(len(order))],
            color=colours[block_km],
            label=f"{block_km} km blocks",
            s=45,
        )

    ax.set_yticks(range(len(order)), labels=order)
    ax.invert_yaxis()
    ax.axvline(0, color="grey", linewidth=1)
    ax.set_xlabel("Mean increase in held-out MAE when shuffled")
    ax.set_title(
        "Buffer forest: permutation importance\n"
        "Joint parks overlap individual park features; rows are not additive"
    )
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "permutation_importance.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nSaved consolidated tables and figures to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()