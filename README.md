# London Greenspace and Mental Health

A reproducible geospatial analysis of public park accessibility and
neighbourhood mental health across London's 32 boroughs.

This project rebuilds and extends my MSc dissertation,
*Quantifying the Link between Urban Green Space and Mental Health:
A Machine Learning Analysis of London’s Neighbourhoods* (2025).

## Research question

Do public park accessibility and coverage improve prediction of
neighbourhood mental health beyond socioeconomic, demographic and
housing characteristics?

The outcome is the Small Area Mental Health Index (SAMHI) for 2021.
Higher scores indicate poorer neighbourhood mental health.

The analysis examines predictive associations, not causal effects.

## Study sample

- 4,988 study LSOAs using 2021 geography, excluding City of London.
- 4,653 neighbourhoods with directly assigned SAMHI observations.
- 335 neighbourhoods excluded from modelling following boundary changes.

SAMHI uses 2011 LSOA geography. Direct assignment is restricted to
unchanged 2011–2021 boundaries rather than imputing missing outcomes.

Exclusions are uneven across boroughs. Excluded neighbourhoods also
differ in density, age structure, education and tenure, limiting how
well the model sample represents the entire study area.

## Approach

The pipeline combines Census 2021, deprivation data, full-resolution
ONS boundaries and OS Open Greenspace.

Park measurements include:

- Straight-line distance to the nearest qualifying pedestrian entrance.
- Public park coverage within each LSOA.
- Public park coverage within 500 m and 1 km of an internal
  representative point.

Overlapping park polygons are combined before measuring coverage.
Buffer calculations include source parks beyond the study boundary.

Models compare:

- A training-set mean baseline.
- Ridge regression.
- Random Forest.

Ridge and Random Forest are evaluated using controls alone and
controls plus alternative park measurements.

Five-fold geographic validation is repeated using 5 km and 10 km
grid blocks. All feature comparisons use the same sample and folds.
Target-derived spatial lag features are excluded.

Additional checks include Westminster 020B exclusion sensitivities,
held-out residual maps, descriptive spatial autocorrelation and
held-out permutation importance.

## Main findings

Full-sample Random Forest results:

| Feature set | 5 km MAE | 5 km pooled R² | 10 km MAE | 10 km pooled R² |
|---|---:|---:|---:|---:|
| Controls | 0.3152 | 0.4226 | 0.3260 | 0.3888 |
| Controls + park entrance distance and within-LSOA coverage | 0.3153 | 0.4228 | 0.3263 | 0.3877 |
| Controls + park entrance distance and buffer coverage | 0.3156 | 0.4237 | 0.3262 | 0.3888 |

The selected park measurements provide negligible additional
predictive value beyond the controls in these experiments.

Income deprivation has the largest held-out permutation importance.
Joint permutation of park features produces a small increase in MAE.

Model errors remain spatially clustered. Excluding Westminster 020B
from training and evaluation does not materially change the overall
conclusion about park features.

These findings do not establish that parks have no mental-health
benefit.

### Model comparison

![Held-out MAE for baseline models using 5 km and 10 km geographic blocks](outputs/results/model_comparison.png)

### Predictive reliance

![Held-out permutation importance for the Random Forest with park buffer features](outputs/results/permutation_importance.png)

Permutation importance measures predictive reliance, not causal effects.
The joint park group overlaps the individual park features; rows are
not additive.

### Geographic validation

![Five validation folds formed from 5 km geographic blocks](outputs/eda/spatial_folds_5km.png)

Neighbourhoods within each block remain together. Training and test
blocks can still be adjacent. Grey areas have no observed target.

## Improvements over the original analysis

- Reconciled the outcome year: the original dataset used 2022 SAMHI
  scores on comparable unchanged areas, while this analysis uses 2021.
- Removed outcome-lag leakage from the predictive models.
- Replaced super-generalised boundaries with full-resolution polygons.
- Added explicit geographic exclusions and sample comparisons.
- Added geographic validation and a linear baseline.
- Separated entrance distance, local coverage and buffer coverage.
- Used held-out permutation importance for model interpretation.
- Verified a clean core rebuild against saved results.

## Limitations

- The greenspace release date remains unverified, so it cannot be
  described as a confirmed 2021 exposure.
- Representative points are not population-weighted residential origins.
- Straight-line distances and circular buffers are not walking routes.
- Park quality, usage, opening hours and transport journeys are not measured.
- Geographic blocks can be adjacent across training and test folds.
- Residual spatial clustering remains.
- Model settings are fixed baselines rather than extensively tuned.
- Feature extensions were explored after inspecting earlier results.
- Neighbourhood associations do not establish individual or causal effects.

## Getting started

Use Python 3.11 or 3.12.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Check the code:

```bash
python -m pytest
python -m ruff check .
```

Raw data must be supplied locally under `data/raw/`. Processed data
are generated under `data/processed/`.

See [data provenance](docs/data-provenance.md) for sources and
limitations, and [reproduction instructions](docs/reproduce.md)
for the required input layout and execution order.

## Reproduction status

A clean core rebuild reproduced the saved 5 km and 10 km fold
assignments and pooled model metrics within the verification
script's numerical tolerance.

This was verified using the existing raw inputs and installed
environment. A fresh dependency installation and every supplementary
output have not been independently verified.

Once reference model outputs exist, run:

```bash
python scripts/verify_core_rebuild.py
```

The verifier uses a temporary workspace and preserves existing results.

## Project structure

```text
src/london_greenspace/   Reusable cleaning and validation functions
scripts/                Data builders, analysis and verification
tests/                  Automated checks
notebooks/original/     Archived dissertation notebooks
docs/                   Provenance, scope and reproduction instructions
data/raw/               Local source datasets
data/processed/         Generated analysis datasets
outputs/                Generated figures and model results
```

## Future extensions

Potential extensions include walking-route accessibility, historical
public transport accessibility and an interactive neighbourhood map.

Transport journey planning is outside the current core analysis.