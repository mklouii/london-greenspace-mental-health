"""Describe spatial clustering in targets and held-out model residuals."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from libpysal.weights import Queen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

RUNS = {
    "5km_all": MODEL_DIR / "5km" / "buffer_comparison",
    "10km_all": MODEL_DIR / "10km" / "buffer_comparison",
    "5km_without_westminster": (
        MODEL_DIR / "5km" / "buffer_comparison" / "without_westminster"
    ),
    "10km_without_westminster": (
        MODEL_DIR / "10km" / "buffer_comparison" / "without_westminster"
    ),
}

MODELS = [
    "ridge_controls",
    "ridge_greenspace",
    "ridge_buffers",
    "forest_controls",
    "forest_greenspace",
    "forest_buffers",
]


def morans_i(values: np.ndarray, weights) -> float:
    """Calculate descriptive global Moran's I using sparse weights."""
    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Values contain missing or infinite entries.")

    centred = values - values.mean()
    denominator = centred @ centred

    if denominator <= 0 or weights.s0 <= 0:
        raise ValueError("Moran's I requires variation and neighbour links.")

    numerator = centred @ (weights.sparse @ centred)

    return float(
        (len(values) / weights.s0) * numerator / denominator
    )


def main() -> None:
    boundaries = gpd.read_file(
        DATA_DIR / "london_lsoa_2021.gpkg"
    ).to_crs(epsg=27700)

    if (
        boundaries["LSOA_Code"].isna().any()
        or boundaries["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid boundary identifiers.")

    results = []

    # Reuse weights where runs have exactly the same sample.
    weight_cache = {}

    for run_name, folder in RUNS.items():
        predictions = pd.read_csv(
            folder / "baseline_oof_predictions.csv"
        )

        if predictions.duplicated(["model", "LSOA_Code"]).any():
            raise ValueError(f"{run_name}: duplicate predictions.")

        sample_codes = None

        for model_name in MODELS:
            model_data = predictions.loc[
                predictions["model"].eq(model_name),
                ["LSOA_Code", "SAMHI_2021", "residual"],
            ].copy()

            if model_data.empty:
                raise ValueError(f"{run_name}: missing {model_name}.")

            codes = set(model_data["LSOA_Code"])

            if sample_codes is None:
                sample_codes = codes
            elif codes != sample_codes:
                raise ValueError("Models were evaluated on different areas.")

            if not codes.issubset(set(boundaries["LSOA_Code"])):
                raise ValueError("Some predictions lack boundary polygons.")

            spatial = boundaries[
                ["LSOA_Code", "geometry"]
            ].merge(
                model_data,
                on="LSOA_Code",
                how="inner",
                validate="one_to_one",
            )

            spatial = spatial.sort_values(
                "LSOA_Code"
            ).reset_index(drop=True)

            cache_key = tuple(spatial["LSOA_Code"])

            if cache_key not in weight_cache:
                weights = Queen.from_dataframe(
                    spatial,
                    ids=spatial["LSOA_Code"].tolist(),
                    silence_warnings=True,
                )

                # Each non-island row sums to one.
                weights.transform = "r"
                weight_cache[cache_key] = weights

            weights = weight_cache[cache_key]

            # Explicitly match values to the spatial weights order.
            aligned = spatial.set_index("LSOA_Code").loc[
                weights.id_order
            ]

            target_i = morans_i(
                aligned["SAMHI_2021"].to_numpy(),
                weights,
            )
            residual_i = morans_i(
                aligned["residual"].to_numpy(),
                weights,
            )

            results.append(
                {
                    "run": run_name,
                    "model": model_name,
                    "n": len(aligned),
                    "islands": len(weights.islands),
                    "connected_components": weights.n_components,
                    "target_moran_i": target_i,
                    "residual_moran_i": residual_i,
                }
            )

    summary = pd.DataFrame(results)

    output_path = MODEL_DIR / "residual_spatial_structure.csv"
    summary.to_csv(output_path, index=False)

    print("DESCRIPTIVE SPATIAL AUTOCORRELATION")
    print(summary.round(4).to_string(index=False))

    print(
        "\nIslands have no observed-sample Queen neighbours. "
        "Their weights remain zero; no artificial links are added."
    )
    print(
        "These are descriptive statistics, not significance tests. "
        "Differences between target and residual Moran's I are not "
        "percentages of spatial dependence explained."
    )
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()