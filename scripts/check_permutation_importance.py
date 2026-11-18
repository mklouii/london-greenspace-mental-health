"""Calculate held-out permutation importance for the buffer forest."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from run_baseline_models import (
    BUFFER_GREENSPACE,
    CONTROLS,
    TARGET,
    build_model,
)
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

N_REPEATS = 10


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-km", type=int, choices=[5, 10], default=5)
    args = parser.parse_args()

    label = f"{args.block_km}km"
    run_dir = (
        PROJECT_ROOT
        / "outputs"
        / "models"
        / label
        / "buffer_comparison"
    )
    output_dir = run_dir / "permutation"
    output_dir.mkdir(parents=True, exist_ok=True)

    features = CONTROLS + BUFFER_GREENSPACE

    data = pd.read_csv(DATA_DIR / "analysis_features_2021.csv")
    folds = pd.read_csv(DATA_DIR / f"spatial_folds_{label}.csv")

    sample = data.loc[
        data[TARGET].notna(),
        ["LSOA_Code", TARGET, *features],
    ].copy()

    if (
        sample["LSOA_Code"].isna().any()
        or sample["LSOA_Code"].duplicated().any()
        or folds["LSOA_Code"].isna().any()
        or folds["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid sample or fold identifiers.")

    if set(sample["LSOA_Code"]) != set(folds["LSOA_Code"]):
        raise ValueError("Sample and fold coverage differ.")

    sample = sample.merge(
        folds[["LSOA_Code", "fold", "spatial_block"]],
        on="LSOA_Code",
        how="left",
        validate="one_to_one",
    )

    if sample[["fold", "spatial_block"]].isna().any().any():
        raise ValueError("Missing fold assignments.")

    if set(sample["fold"]) != {1, 2, 3, 4, 5}:
        raise ValueError("Expected five folds.")

    if not np.isfinite(sample[[TARGET, *features]].to_numpy()).all():
        raise ValueError("Required values are missing or infinite.")

    # Check that refitted models reproduce the saved baseline.
    saved = pd.read_csv(run_dir / "baseline_oof_predictions.csv")
    saved = saved.loc[
        saved["model"].eq("forest_buffers")
    ].copy()

    if (
        saved["LSOA_Code"].duplicated().any()
        or set(saved["LSOA_Code"]) != set(sample["LSOA_Code"])
    ):
        raise ValueError("Saved forest predictions do not match this sample.")

    saved = saved.set_index("LSOA_Code")

    groups = {feature: [feature] for feature in features}
    groups["parks_joint"] = BUFFER_GREENSPACE

    records = []

    for fold in sorted(sample["fold"].unique()):
        train = sample.loc[sample["fold"] != fold]
        test = sample.loc[sample["fold"] == fold]

        if set(train["spatial_block"]) & set(test["spatial_block"]):
            raise ValueError("Training and test geographic blocks overlap.")

        model = build_model("forest_buffers")
        model.fit(train[features], train[TARGET])

        x_test = test[features].copy()
        y_test = test[TARGET].to_numpy()

        predicted = model.predict(x_test)
        expected = saved.loc[test["LSOA_Code"], "prediction"].to_numpy()

        if not np.allclose(predicted, expected, rtol=1e-8, atol=1e-8):
            raise ValueError(
                "Refitted predictions differ from the saved baseline. "
                "Check whether model settings, data or row order changed."
            )

        baseline_mae = mean_absolute_error(y_test, predicted)

        # Reuse the same permutations across feature groups for
        # comparable Monte Carlo perturbations.
        rng = np.random.default_rng(42 + int(fold))
        permutations = [
            rng.permutation(len(test))
            for _ in range(N_REPEATS)
        ]

        for group_name, columns in groups.items():
            for repeat, order in enumerate(permutations, start=1):
                shuffled = x_test.copy()

                # Use one shared row permutation for grouped columns.
                shuffled[columns] = (
                    x_test.iloc[order][columns].to_numpy()
                )

                shuffled_mae = mean_absolute_error(
                    y_test,
                    model.predict(shuffled),
                )

                records.append(
                    {
                        "fold": int(fold),
                        "feature_group": group_name,
                        "repeat": repeat,
                        "n_test": len(test),
                        "baseline_mae": baseline_mae,
                        "shuffled_mae": shuffled_mae,
                        "mae_increase": shuffled_mae - baseline_mae,
                    }
                )

        print(f"Completed fold {fold}", flush=True)

    results = pd.DataFrame(records)

    # First average repeat-level results within each fold.
    fold_summary = (
        results.groupby(["feature_group", "fold"], as_index=False)
        .agg(
            mean_mae_increase=("mae_increase", "mean"),
            repeat_sd=("mae_increase", "std"),
            n_test=("n_test", "first"),
        )
    )

    # Fold variation describes geographic variability.
    # It is not a confidence interval or a significance test.
    summary = (
        fold_summary.groupby("feature_group")
        .agg(
            mean_mae_increase=("mean_mae_increase", "mean"),
            fold_sd=("mean_mae_increase", "std"),
            min_fold_increase=("mean_mae_increase", "min"),
            max_fold_increase=("mean_mae_increase", "max"),
        )
        .sort_values("mean_mae_increase", ascending=False)
    )

    results.to_csv(output_dir / "permutation_repeats.csv", index=False)
    fold_summary.to_csv(
        output_dir / "permutation_by_fold.csv",
        index=False,
    )
    summary.to_csv(output_dir / "permutation_summary.csv")

    print("\nHELD-OUT PERMUTATION IMPORTANCE")
    print(summary.round(5).to_string())
    print("\nPositive MAE increase means shuffling worsened prediction.")
    print("parks_joint overlaps the individual park features; do not sum rows.")
    print("Fold SD is descriptive variation, not a confidence interval.")
    print(f"\nSaved: {output_dir}")


if __name__ == "__main__":
    main()