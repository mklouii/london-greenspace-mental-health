"""Plot held-out predictions, map errors and inspect extreme observations."""

from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
RUN_DIR = MODEL_DIR / "5km" / "buffer_comparison"
OUTPUT_DIR = RUN_DIR / "diagnostics"

TARGET = "SAMHI_2021"
EXTREME_CODE = "E01004732"

MODELS = {
    "forest_controls": "Random Forest: controls",
    "forest_greenspace": "Random Forest: controls + parks",
}


def main() -> None:
    predictions = pd.read_csv(
        RUN_DIR / "baseline_oof_predictions.csv"
    )

    boundaries = gpd.read_file(
        DATA_DIR / "london_lsoa_2021.gpkg"
    ).to_crs(epsg=27700)

    lookup = pd.read_csv(
        DATA_DIR / "lsoa_lookup_2021.csv",
        usecols=["LSOA_Code", "LSOA_Name"],
    )

    if predictions.duplicated(["model", "LSOA_Code"]).any():
        raise ValueError("Duplicate model–neighbourhood predictions.")

    if (
        boundaries["LSOA_Code"].isna().any()
        or boundaries["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid boundary identifiers.")

    numeric = predictions[[TARGET, "prediction", "residual"]]

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Predictions contain missing or infinite values.")

    if not np.allclose(
        predictions["residual"],
        predictions[TARGET] - predictions["prediction"],
    ):
        raise ValueError("Residuals do not match observed minus predicted.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    predictions = predictions.merge(
        lookup,
        on="LSOA_Code",
        how="left",
        validate="many_to_one",
    )

    if predictions["LSOA_Name"].isna().any():
        raise ValueError("Missing neighbourhood names.")

    predictions["absolute_error"] = predictions["residual"].abs()

    # Use common axes so the two models are visually comparable.
    selected = predictions.loc[
        predictions["model"].isin(MODELS)
    ].copy()

    lower = selected[[TARGET, "prediction"]].min().min()
    upper = selected[[TARGET, "prediction"]].max().max()
    padding = 0.05 * (upper - lower)
    limits = (lower - padding, upper + padding)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
        sharex=True,
        sharey=True,
    )

    for ax, (model, title) in zip(axes, MODELS.items()):
        group = selected.loc[selected["model"] == model]

        ax.scatter(
            group[TARGET],
            group["prediction"],
            s=10,
            alpha=0.25,
            color="#287D75",
            rasterized=True,
        )

        ax.plot(
            limits,
            limits,
            linestyle="--",
            color="black",
            linewidth=1,
        )

        extreme = group.loc[group["LSOA_Code"] == EXTREME_CODE]

        if not extreme.empty:
            row = extreme.iloc[0]
            ax.annotate(
                "Westminster 020B",
                xy=(row[TARGET], row["prediction"]),
                xytext=(-12, 18),
                textcoords="offset points",
                ha="right",
                arrowprops={"arrowstyle": "->", "color": "#B34824"},
                fontsize=9,
            )

        ax.set(
            title=title,
            xlabel="Observed SAMHI 2021",
            ylabel="Held-out predicted SAMHI",
            xlim=limits,
            ylim=limits,
        )
        ax.set_aspect("equal", adjustable="box")
        ax.spines[["top", "right"]].set_visible(False)

    fig.suptitle("Out-of-fold predictions: dashed line = perfect prediction")
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "observed_vs_predicted.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Use the same symmetric colour scale for both residual maps.
    # Saturate colours beyond the 98th percentile to keep the map
    # readable. All observations remain included in the map and CSV.
    colour_limit = float(
        selected["absolute_error"].quantile(0.98)
    )

    if colour_limit <= 0:
        colour_limit = 1.0

    fig, axes = plt.subplots(1, 2, figsize=(14, 8))

    for ax, (model, title) in zip(axes, MODELS.items()):
        group = selected.loc[selected["model"] == model]

        if not set(group["LSOA_Code"]).issubset(
            set(boundaries["LSOA_Code"])
        ):
            raise ValueError("Predictions lack matching boundaries.")

        mapped = boundaries[["LSOA_Code", "geometry"]].merge(
            group[["LSOA_Code", "residual"]],
            on="LSOA_Code",
            how="left",
            validate="one_to_one",
        )

        mapped.plot(
            column="residual",
            ax=ax,
            cmap="RdBu_r",
            vmin=-colour_limit,
            vmax=colour_limit,
            edgecolor="none",
            missing_kwds={"color": "#D9D9D9"},
        )

        ax.set_title(title)
        ax.set_axis_off()

    colour_bar = fig.colorbar(
        plt.cm.ScalarMappable(
            norm=plt.Normalize(-colour_limit, colour_limit),
            cmap="RdBu_r",
        ),
        ax=axes.tolist(),
        shrink=0.6,
        extend="both",
    )
    colour_bar.set_label("Residual = observed − predicted SAMHI")

    fig.suptitle(
        "Held-out errors: red = underprediction; blue = overprediction\n"
        "Grey = no evaluated target; colour extremes are saturated"
    )
    fig.savefig(
        OUTPUT_DIR / "residual_maps.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    largest_errors = (
        selected.sort_values("absolute_error", ascending=False)
        .groupby("model", sort=False)
        .head(10)
    )

    error_columns = [
        "model",
        "LSOA_Code",
        "LSOA_Name",
        "LAD_Name",
        "fold",
        TARGET,
        "prediction",
        "residual",
        "absolute_error",
    ]

    largest_errors[error_columns].to_csv(
        OUTPUT_DIR / "largest_errors.csv",
        index=False,
    )

    # Positive mean residual indicates systematic underprediction.
    borough_errors = (
        selected.groupby(["model", "LAD_Name"])
        .agg(
            n=("LSOA_Code", "size"),
            mae=("absolute_error", "mean"),
            mean_residual=("residual", "mean"),
        )
        .reset_index()
    )

    borough_errors.to_csv(
        OUTPUT_DIR / "borough_errors.csv",
        index=False,
    )

    # This changes evaluation rows only. It is NOT a refit without
    # Westminster: its target still appeared in some training folds.
    sensitivity_records = []

    for model, group in predictions.groupby("model"):
        for label, subset in [
            ("All evaluated areas", group),
            (
                "Evaluation excluding Westminster 020B",
                group.loc[group["LSOA_Code"] != EXTREME_CODE],
            ),
        ]:
            sensitivity_records.append(
                {
                    "model": model,
                    "evaluation_sample": label,
                    "n": len(subset),
                    "mae": mean_absolute_error(
                        subset[TARGET], subset["prediction"]
                    ),
                    "rmse": np.sqrt(
                        mean_squared_error(
                            subset[TARGET], subset["prediction"]
                        )
                    ),
                    "r2": r2_score(
                        subset[TARGET], subset["prediction"]
                    ),
                }
            )

    sensitivity = pd.DataFrame(sensitivity_records)
    sensitivity.to_csv(
        OUTPUT_DIR / "evaluation_extreme_sensitivity.csv",
        index=False,
    )

    print("LARGEST FOREST ERRORS")
    print(
        largest_errors[error_columns]
        .round(3)
        .to_string(index=False)
    )

    print("\nEVALUATION-ONLY EXTREME SENSITIVITY")
    print(sensitivity.round(4).to_string(index=False))

    print(
        "\nThese sensitivity scores reuse existing predictions; "
        "models have not been refitted."
    )
    print(f"\nSaved diagnostics to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()