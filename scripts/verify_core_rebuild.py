"""Verify a clean core rebuild without overwriting existing results."""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

BUILD_SCRIPTS = [
    "build_census.py",
    "build_lsoa_lookup.py",
    "build_samhi.py",
    "build_deprivation.py",
    "build_london_boundaries.py",
    "build_greenspace.py",
    "build_greenspace_accessibility.py",
    "build_park_buffers.py",
    "build_analysis_table.py",
    "build_analysis_features.py",
]


def main() -> None:
    # Load the reference metrics before starting the rebuild.
    references = {}

    for block_km in [5, 10]:
        path = (
            PROJECT_ROOT
            / "outputs/models"
            / f"{block_km}km"
            / "buffer_comparison/baseline_pooled_metrics.csv"
        )
        references[block_km] = pd.read_csv(path).set_index("model")

    # TemporaryDirectory removes the scratch copy on completion or failure.
    with TemporaryDirectory(prefix="london-core-rebuild-") as folder:
        scratch = Path(folder)

        shutil.copytree(PROJECT_ROOT / "scripts", scratch / "scripts")
        shutil.copytree(PROJECT_ROOT / "src", scratch / "src")

        (scratch / "data").mkdir()

        # Reuse existing raw inputs without duplicating large downloads.
        # The core builders read these inputs and write to data/processed.
        (scratch / "data/raw").symlink_to(
            PROJECT_ROOT / "data/raw",
            target_is_directory=True,
        )

        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(scratch / "src")
        environment["PYTHONHASHSEED"] = "0"

        def run(script: str, *arguments: str) -> None:
            print(
                f"\nRUNNING: {script} {' '.join(arguments)}",
                flush=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    str(scratch / "scripts" / script),
                    *arguments,
                ],
                cwd=scratch,
                env=environment,
                check=True,
            )

        for script in BUILD_SCRIPTS:
            run(script)

        for block_km in [5, 10]:
            arguments = ("--block-km", str(block_km))

            run("build_spatial_folds.py", *arguments)
            run("run_baseline_models.py", *arguments)

            # Compare the exact neighbourhood-to-fold assignments.
            filename = f"spatial_folds_{block_km}km.csv"

            original_folds = pd.read_csv(
                PROJECT_ROOT / "data/processed" / filename
            ).sort_values("LSOA_Code").reset_index(drop=True)

            rebuilt_folds = pd.read_csv(
                scratch / "data/processed" / filename
            ).sort_values("LSOA_Code").reset_index(drop=True)

            pd.testing.assert_frame_equal(
                original_folds,
                rebuilt_folds,
            )

            rebuilt_path = (
                scratch
                / "outputs/models"
                / f"{block_km}km"
                / "buffer_comparison/baseline_pooled_metrics.csv"
            )

            rebuilt = pd.read_csv(rebuilt_path).set_index("model")
            reference = references[block_km]

            if set(reference.index) != set(rebuilt.index):
                raise ValueError("Rebuilt model names differ.")

            rebuilt = rebuilt.reindex(reference.index)
            columns = ["n", "mae", "rmse", "r2"]

            if not np.allclose(
                reference[columns].to_numpy(),
                rebuilt[columns].to_numpy(),
                rtol=1e-8,
                atol=1e-8,
            ):
                print("\nREFERENCE")
                print(reference[columns])
                print("\nREBUILT")
                print(rebuilt[columns])
                raise ValueError(
                    f"{block_km} km rebuilt metrics differ."
                )

            print(
                f"\nPASS: {block_km} km folds and pooled metrics reproduce.",
                flush=True,
            )

    print("\nPASS: clean core rebuild completed.")
    print("Existing processed files and outputs were not overwritten.")
    print(
        "This verifies the current inputs and installed environment; "
        "it does not verify a fresh dependency installation."
    )


if __name__ == "__main__":
    main()