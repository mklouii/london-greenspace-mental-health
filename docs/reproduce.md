# Reproducing the analysis

Run all commands from the project root with the virtual environment active.

Raw datasets are not bundled. Their sources, dates and geographic
limitations are recorded in docs/data-provenance.md.

The commands below regenerate derived files and overwrite outputs
at the same paths. A clean core rebuild was verified in a temporary directory using
the existing raw inputs and installed environment. Both 5 km and
10 km fold assignments and pooled model metrics reproduced within
the verification script's tolerance.

This check does not verify a fresh dependency installation or
regenerate every diagnostic and sensitivity output.

## Environment

Use Python 3.11 or 3.12.

## Clean core rebuild verification

Run from the project root:

    python scripts/verify_core_rebuild.py

This rebuilds the core data pipeline and full-sample model comparisons
in a temporary directory, then compares fold assignments and pooled
metrics against the saved results. Existing outputs are preserved.

```bash
python -m pip install -e '.[dev]'
python -m pytest
python -m ruff check .
```

## 1. Census and study-area lookup

Census must be built before the lookup because the lookup builder
checks its geographic coverage against the processed Census table.

```bash
python scripts/build_census.py
python scripts/build_lsoa_lookup.py
```

Expected study area: 4,988 LSOAs, excluding City of London.

The Census build requires the six main Census files and their
separate Merton supplements under data/raw/census/.

## 2. Outcome and deprivation

```bash
python scripts/build_samhi.py
python scripts/build_deprivation.py
```

Each output retains all study LSOAs. Directly assigned observations
are restricted to unchanged 2011–2021 boundaries.

Expected observed SAMHI targets: 4,653.
Expected missing targets: 335.

## 3. Spatial measurements

The boundary builder requires the full-resolution BFC shapefile and
its companion files under data/raw/boundaries/lsoa_2021_bfc/.

Greenspace requires TQ and TL site and access-point shapefiles,
including their companion files, under data/raw/greenspace/.

```bash
python scripts/build_london_boundaries.py
python scripts/build_greenspace.py
python scripts/build_greenspace_accessibility.py
python scripts/build_park_buffers.py
```

Use full-resolution boundaries for measurement.

Park buffers use unclipped source tiles, allowing parks across
the London study boundary to contribute.

## 4. Combined analysis and features

```bash
python scripts/build_analysis_table.py
python scripts/build_analysis_features.py
```

The full table retains 4,988 neighbourhoods. Models use the
4,653 neighbourhoods with observed SAMHI 2021.

Crime, prescriptions and HPI are outside the primary model inputs.

## 5. Exploratory analysis

```bash
python scripts/eda_sample.py
python scripts/eda_greenspace_relationships.py
```

Outputs include sample exclusions, distributions and descriptive
greenspace–SAMHI relationships.

## 6. Geographic folds

```bash
python scripts/build_spatial_folds.py --block-km 5
python scripts/build_spatial_folds.py --block-km 10
```

Five folds group neighbourhoods into fixed British National Grid
blocks. No target values determine assignment.

Training and test blocks may be adjacent; these are not buffered
holdouts.

## 7. Model comparisons

```bash
python scripts/run_baseline_models.py --block-km 5
python scripts/run_baseline_models.py --block-km 10
```

Compare the mean baseline, Ridge and Random Forest, with controls
alone and two park feature specifications.

Results are saved under:
- outputs/models/5km/buffer_comparison/
- outputs/models/10km/buffer_comparison/

## 8. Westminster sensitivity

```bash
python scripts/run_baseline_models.py --block-km 5 --exclude-westminster
python scripts/run_baseline_models.py --block-km 10 --exclude-westminster
```

These runs exclude Westminster 020B from both training and
evaluation, retaining the original fold assignments.

Results use separate without_westminster/ subfolders.
Full-sample results remain primary.

## 9. Diagnostics and interpretation

```bash
python scripts/diagnose_baseline_models.py
python scripts/check_residual_spatial_structure.py
python scripts/check_permutation_importance.py --block-km 5
python scripts/check_permutation_importance.py --block-km 10
python scripts/summarise_model_results.py
```

Prediction plots use the full-sample 5 km run.
Spatial residual diagnostics cover both block sizes and sample
sensitivities.

Permutation importance refits the buffer forests and checks that
their predictions reproduce the saved full-sample runs.

Consolidated tables and figures are saved under outputs/results/.

## Optional crime pipeline

```bash
python scripts/build_crime.py
python scripts/check_crime_output.py
python scripts/build_crime_12m.py
```

The annual output covers May 2024–April 2025 and is not included
in the primary 2021 models.

## Interpretation limits

- Predictive associations do not establish causal effects.
- Changed-boundary exclusions affect boroughs unevenly.
- The greenspace release date remains unverified.
- Representative points are not population-weighted origins.
- Straight-line distances and buffers are not walking routes.
- Model settings are fixed baselines, not comprehensively tuned.
- Feature extensions were explored after inspecting earlier results.