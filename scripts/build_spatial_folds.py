"""Assign observed-target neighbourhoods to geographic validation folds."""

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "eda"

N_FOLDS = 5

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--block-km", type=int, default=5)
    args = parser.parse_args()

    if args.block_km <= 0:
        raise ValueError("Block size must be positive.")

    block_size_m = args.block_km * 1000
    label = f"{args.block_km}km"

    output_path = DATA_DIR / f"spatial_folds_{label}.csv"
    figure_path = FIGURE_DIR / f"spatial_folds_{label}.png"
    data = pd.read_csv(
        DATA_DIR / "analysis_features_2021.csv",
        usecols=["LSOA_Code", "SAMHI_2021"],
    )

    boundaries = gpd.read_file(
        DATA_DIR / "london_lsoa_2021.gpkg"
    )

    for name, frame in [
        ("Analysis table", data),
        ("Boundaries", boundaries),
    ]:
        if (
            frame["LSOA_Code"].isna().any()
            or frame["LSOA_Code"].duplicated().any()
        ):
            raise ValueError(f"{name} has invalid identifiers.")

    if set(data["LSOA_Code"]) != set(boundaries["LSOA_Code"]):
        raise ValueError("Analysis and boundary coverage differ.")

    if boundaries.crs is None:
        raise ValueError("Boundaries have no coordinate reference system.")

    boundaries = boundaries.to_crs(epsg=27700)

    # Only observed outcomes enter model evaluation.
    sample_codes = data.loc[
        data["SAMHI_2021"].notna(),
        ["LSOA_Code"],
    ]

    spatial = boundaries[["LSOA_Code", "geometry"]].merge(
        sample_codes,
        on="LSOA_Code",
        how="inner",
        validate="one_to_one",
    )

    spatial = spatial.sort_values("LSOA_Code").reset_index(drop=True)

    if (
        spatial.geometry.isna().any()
        or spatial.geometry.is_empty.any()
        or not spatial.geometry.is_valid.all()
    ):
        raise ValueError("Invalid sample geometries.")

    # Fixed grid anchored to British National Grid coordinates.
    # Centroids assign whole neighbourhoods to blocks; polygons
    # are not cut into pieces.
    centres = spatial.geometry.centroid

    spatial["grid_easting"] = np.floor(
        centres.x / block_size_m
    ).astype(int)

    spatial["grid_northing"] = np.floor(
        centres.y / block_size_m
    ).astype(int)

    spatial["spatial_block"] = (
        spatial["grid_easting"].astype(str)
        + "_"
        + spatial["grid_northing"].astype(str)
    )

    if spatial["spatial_block"].nunique() < N_FOLDS:
        raise ValueError("Too few geographic blocks.")

    splitter = GroupKFold(n_splits=N_FOLDS)
    folds = np.full(len(spatial), -1, dtype=int)

    # No outcome values are used to assign folds.
    for fold, (_, test_indices) in enumerate(
        splitter.split(
            X=spatial[["LSOA_Code"]],
            groups=spatial["spatial_block"],
        ),
        start=1,
    ):
        folds[test_indices] = fold

    spatial["fold"] = folds

    if spatial["fold"].eq(-1).any():
        raise ValueError("Some neighbourhoods lack a fold.")

    if (
        spatial.groupby("spatial_block")["fold"]
        .nunique()
        .ne(1)
        .any()
    ):
        raise ValueError("A geographic block crosses folds.")

    summary = spatial.groupby("fold").agg(
        neighbourhoods=("LSOA_Code", "size"),
        geographic_blocks=("spatial_block", "nunique"),
    )

    print(f"Observed-target neighbourhoods: {len(spatial):,}")
    print(f"Block width: {block_size_m:,} metres")
    print(f"Total geographic blocks: {spatial['spatial_block'].nunique()}")
    print("\nFOLD SIZES")
    print(summary.to_string())

    output_columns = [
        "LSOA_Code",
        "spatial_block",
        "grid_easting",
        "grid_northing",
        "fold",
    ]

    spatial[output_columns].to_csv(output_path, index=False)

    colours = [
        "#0072B2",
        "#E69F00",
        "#009E73",
        "#CC79A7",
        "#D55E00",
    ]

    fig, ax = plt.subplots(figsize=(10, 10))

    # Grey shows study areas excluded because their target is missing.
    boundaries.plot(
        ax=ax,
        color="#D9D9D9",
        edgecolor="none",
    )

    for fold, colour in enumerate(colours, start=1):
        spatial.loc[spatial["fold"] == fold].plot(
            ax=ax,
            color=colour,
            edgecolor="none",
        )

    handles = [
        Patch(facecolor=colour, label=f"Fold {fold}")
        for fold, colour in enumerate(colours, start=1)
    ]
    handles.append(
        Patch(facecolor="#D9D9D9", label="No observed target")
    )

    ax.legend(handles=handles, loc="lower left", frameon=False)
    
    figure_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        figure_path,
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nSaved: {output_path}")
    print(f"Saved: {figure_path}")
    ax.set_axis_off()

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "spatial_folds_5km.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nSaved: {output_path}")
    print(f"Saved: {figure_path}")


if __name__ == "__main__":
    main()