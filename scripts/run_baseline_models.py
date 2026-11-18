"""Compare baseline models using saved geographic validation folds."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "SAMHI_2021"

# Income deprivation is deliberately used instead of composite IMD.
CONTROLS = [
    "Income_Deprivation",
    "log_population_density",
    "higher_education_share",
    "professional_share",
    "rented_household_share",
    "flat_share",
    "age_15_29_share",
    "age_65_plus_share",
]

GREENSPACE = [
    "nearest_public_park_access_m",
    "public_park_pct",
]

BUFFER_GREENSPACE = [
    "nearest_public_park_access_m",
    "park_coverage_500m_pct",
    "park_coverage_1000m_pct",
]

def calculate_metrics(
    observed: pd.Series,
    predicted: np.ndarray,
) -> dict:
    """Calculate error and explained-variance metrics."""
    return {
        "mae": mean_absolute_error(observed, predicted),
        "rmse": np.sqrt(mean_squared_error(observed, predicted)),
        "r2": r2_score(observed, predicted),
    }


def build_model(name: str):
    """Return a fresh estimator for each training fold."""
    if name == "mean":
        return DummyRegressor(strategy="mean")

    if name.startswith("ridge"):
        # Scaling is learned from the training fold only.
        return make_pipeline(
            StandardScaler(),
            Ridge(alpha=10.0),
        )

    if name.startswith("forest"):
        return RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=5,
            max_features=1.0,
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-km", type=int, default=5)
    parser.add_argument(
        "--exclude-westminster",
        action="store_true",
        help="Exclude Westminster 020B from training and evaluation.",
    )
    args = parser.parse_args()

    if args.block_km <= 0:
        raise ValueError("Block size must be positive.")

    label = f"{args.block_km}km"
    output_dir = (
        PROJECT_ROOT / "outputs" / "models" / label / "buffer_comparison"
    )
    if args.exclude_westminster:
        output_dir = output_dir / "without_westminster"
    data = pd.read_csv(DATA_DIR / "analysis_features_2021.csv")
    folds = pd.read_csv(DATA_DIR / f"spatial_folds_{label}.csv")

    sample = data.loc[
        data[TARGET].notna(),
                [
            "LSOA_Code",
            "LAD_Name",
            TARGET,
            *CONTROLS,
            *GREENSPACE,
            "park_coverage_500m_pct",
            "park_coverage_1000m_pct",
        ],
    ].copy()

    for name, frame in [("Sample", sample), ("Folds", folds)]:
        if (
            frame["LSOA_Code"].isna().any()
            or frame["LSOA_Code"].duplicated().any()
        ):
            raise ValueError(f"{name} has invalid identifiers.")

    if set(sample["LSOA_Code"]) != set(folds["LSOA_Code"]):
        raise ValueError("Sample and fold identifiers differ.")

    sample = sample.merge(
        folds[["LSOA_Code", "fold", "spatial_block"]],
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if args.exclude_westminster:
        excluded = sample["LSOA_Code"].eq("E01004732")

        if excluded.sum() != 1:
            raise ValueError("Expected exactly one Westminster 020B row.")

        sample = sample.loc[~excluded].copy()

        print(
            "Excluding Westminster 020B from training and evaluation. "
            f"Remaining neighbourhoods: {len(sample):,}"
        )

    if sample[["fold", "spatial_block"]].isna().any().any():
        raise ValueError("Missing validation assignments.")

    if set(sample["fold"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected five validation folds.")

    if sample.groupby("spatial_block")["fold"].nunique().gt(1).any():
        raise ValueError("A geographic block crosses folds.")

    required = [
        TARGET,
        *CONTROLS,
        *GREENSPACE,
        "park_coverage_500m_pct",
        "park_coverage_1000m_pct",
    ]

    if not np.isfinite(sample[required].to_numpy()).all():
        raise ValueError("Required model variables are missing or infinite.")

    feature_sets = {
        # DummyRegressor ignores the input feature values.
        "mean": CONTROLS,
        "ridge_controls": CONTROLS,
        "ridge_greenspace": CONTROLS + GREENSPACE,
        "forest_controls": CONTROLS,
        "forest_greenspace": CONTROLS + GREENSPACE,
        "ridge_buffers": CONTROLS + BUFFER_GREENSPACE,
        "forest_buffers": CONTROLS + BUFFER_GREENSPACE,
    }

    fold_records = []
    prediction_records = []

    for model_name, features in feature_sets.items():
        for fold in sorted(sample["fold"].unique()):
            test_mask = sample["fold"].eq(fold)
            train = sample.loc[~test_mask]
            test = sample.loc[test_mask]

            train_blocks = set(train["spatial_block"])
            test_blocks = set(test["spatial_block"])

            if train_blocks & test_blocks:
                raise ValueError("Training and test blocks overlap.")

            model = build_model(model_name)
            model.fit(train[features], train[TARGET])

            predicted = model.predict(test[features])
            metrics = calculate_metrics(test[TARGET], predicted)

            fold_records.append(
                {
                    "model": model_name,
                    "fold": int(fold),
                    "n_train": len(train),
                    "n_test": len(test),
                    **metrics,
                }
            )

            predictions = test[
                ["LSOA_Code", "LAD_Name", "fold", "spatial_block", TARGET]
            ].copy()

            predictions["model"] = model_name
            predictions["prediction"] = predicted
            predictions["residual"] = test[TARGET] - predicted

            prediction_records.append(predictions)

            print(
                f"{model_name} | fold {fold} | "
                f"MAE {metrics['mae']:.3f} | "
                f"RMSE {metrics['rmse']:.3f} | "
                f"R² {metrics['r2']:.3f}",
                flush=True,
            )

    fold_results = pd.DataFrame(fold_records)
    predictions = pd.concat(prediction_records, ignore_index=True)

    if predictions.duplicated(["model", "LSOA_Code"]).any():
        raise ValueError("Duplicate held-out predictions.")

    pooled_records = []

    for model_name, group in predictions.groupby("model"):
        if len(group) != len(sample):
            raise ValueError("Incomplete held-out predictions.")

        pooled_records.append(
            {
                "model": model_name,
                "n": len(group),
                **calculate_metrics(
                    group[TARGET],
                    group["prediction"].to_numpy(),
                ),
            }
        )

    pooled = pd.DataFrame(pooled_records).set_index("model")

    fold_summary = (
        fold_results.groupby("model")[["mae", "rmse", "r2"]]
        .agg(["mean", "std"])
    )

    # Paired comparisons use the same test fold for both feature sets.
    delta_records = []

    for family in ["ridge", "forest"]:
        controls = fold_results.loc[
            fold_results["model"].eq(f"{family}_controls")
        ].set_index("fold")

        for variant in ["greenspace", "buffers"]:
            comparison = fold_results.loc[
                fold_results["model"].eq(f"{family}_{variant}")
            ].set_index("fold")

            for fold in controls.index:
                delta_records.append(
                    {
                        "family": family,
                        "variant": variant,
                        "fold": fold,
                        "mae_change": (
                            comparison.loc[fold, "mae"]
                            - controls.loc[fold, "mae"]
                        ),
                        "rmse_change": (
                            comparison.loc[fold, "rmse"]
                            - controls.loc[fold, "rmse"]
                        ),
                        "r2_change": (
                            comparison.loc[fold, "r2"]
                            - controls.loc[fold, "r2"]
                        ),
                    }
                )

    deltas = pd.DataFrame(delta_records)

    output_dir.mkdir(parents=True, exist_ok=True)

    fold_results.to_csv(
        output_dir / "baseline_fold_metrics.csv",
        index=False,
    )
    predictions.to_csv(
        output_dir / "baseline_oof_predictions.csv",
        index=False,
    )
    pooled.to_csv(output_dir / "baseline_pooled_metrics.csv")
    fold_summary.to_csv(output_dir / "baseline_fold_summary.csv")
    deltas.to_csv(
        output_dir / "baseline_greenspace_changes.csv",
        index=False,
    )

    print("\nPOOLED OUT-OF-FOLD PERFORMANCE")
    print(pooled.sort_values("mae").round(4).to_string())

    print("\nFOLD MEANS AND STANDARD DEVIATIONS")
    print(fold_summary.round(4).to_string())

    print("\nMEAN CHANGE AFTER ADDING GREENSPACE")
    print(
        deltas.groupby(["family", "variant"])[
            ["mae_change", "rmse_change", "r2_change"]
        ]
        .mean()
        .round(4)
        .to_string()
    )

    print("\nNegative error changes and positive R² changes favour greenspace.")
    print(f"Saved results to: {output_dir}")


if __name__ == "__main__":
    main()