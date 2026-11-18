# Dissertation review and improvement plan

Reviewed 18 November 2026 against the supplied dissertation, original GeoPackage,
archived notebooks and current processed files. These are audit findings and proposed
analysis decisions, not new model results.

## Scope

Rebuild the London neighbourhood greenspace and mental health analysis as a
reproducible project. Leave HPI out for now. Develop the interactive app after the
analysis is validated. Distinguish neighbourhood associations from individual or
causal effects.

## Verified findings

1. **Outcome year discrepancy.** The dissertation describes SAMHI 2021. On all
   4,651 unchanged LSOAs shared by the original GeoPackage and current target
   table, original `SAMHI_Score` matches raw `samhi_index.2022` within 1e-8.
   None matches raw 2021 within that tolerance. The current pipeline explicitly
   selects 2021. Resolve and label the year before comparing performance.
2. **Outcome leakage.** In `Final EDA & Modelling.ipynb`, cell index 93 computes
   `lag_SAMHI` on the entire analysis dataset. Cell index 103 subsequently makes
   the final random split. Held-out labels can therefore enter training features.
   Exclude outcome lags from the primary predictive model. The published R2 of
   0.502 is a historical result, not an accepted validation benchmark.
3. **Spatial lag definition.** That same cell uses Queen weights without explicit
   row standardisation, so its lag is a neighbour sum rather than the weighted
   average described in the dissertation. Its empty-neighbour sum is zero; the
   subsequent missing-value filter does not actually remove such islands.
4. **Feature importance mismatch.** The dissertation describes permutation
   importance, but cell index 110 plots `feature_importances_` from a fitted
   forest (impurity importance). Recompute permutation importance on held-out
   folds and label the method accurately.
5. **Coverage differs.** Original GeoPackage: 4,805 unique LSOAs, 32 boroughs,
   EPSG:27700. Current study lookup: 4,988 LSOAs. Current SAMHI: 4,653 observed,
   335 missing following boundary changes. The original includes 154 rows with
   no directly assigned target under the current unchanged-boundary rule.
   Investigate original allocation; do not infer that those 154 values are valid.
6. **Dates differ.** Annual crime covers May 2024-April 2025; prescriptions cover
   April 2024-March 2025. Neither is contemporaneous with 2021 or 2022 SAMHI.
   Establish the greenspace source edition from provenance, not output filenames.
7. **Prescriptions represent practice locations.** The dissertation already
   rejected practice prescribing as the main outcome because of geographic
   coverage. Current annual prescribing represents 1,042 practice-location LSOAs;
   it is not a resident-level neighbourhood mental health measure.
8. **Greenspace measures have changed.** The rebuild has coverage measures and
   distances to mapped access points. These differ from original centroid-to-site
   distances and the composite area/distance/population-density index. Keep
   component measures separate in the primary analysis. Entrance distances are
   straight-line distances, not measured walking routes or times.

## Ordered work

### 1. Resolve target and sample

- Retain 2021 as the provisional primary target to match Census 2021; document
  that this is a substantive change from the supplied original dataset.
- Build a 2022 target sensitivity analysis on the same unchanged-boundary sample.
- Produce an LSOA inclusion/exclusion ledger with borough and boundary-change
  flags. Report the differences between included and excluded neighbourhoods.
- Keep City of London identifiable and compare results with and without it;
  avoid silently inheriting the original exclusion.

### 2. Build an audited analysis table

- Start from all 4,988 London LSOAs; use validated one-to-one left joins.
- Join census, target, deprivation and greenspace components. Preserve missing
  targets in the full table; exclude them only when constructing model samples.
- Derive census proportions using the appropriate population for each table,
  plus population density with explicit area units.
- Preserve crime as a separate dataset. Use the existing recent crime output in
  a clearly labelled sensitivity model; seek a matched-period source before
  treating it as a contemporaneous primary predictor.
- Leave prescriptions and HPI outside the primary feature table.
- Review overlap between composite IMD and the mental health target. Compare
  income deprivation against overall IMD rather than treating them as equivalent.

### 3. Rebuild EDA around the research question

- Map target, park access, coverage and deprivation, with missing areas visible.
- Inspect distributions, extreme distances, population denominators and zero
  mapped coverage. Zero coverage is distinct from a missing measurement.
- Compare greenspace distributions across deprivation groups; avoid the original
  area/IMD equity ratio, which mixes the exposure and deprivation mechanically.
- Add 500 m and 1 km buffer coverage as a subsequent feature extension with
  overlap-safe area calculations and source coverage beyond the London boundary.

### 4. Compare models under the same validation

- Fix spatial folds before selecting features or tuning. Compare geographic
  blocks, a borough holdout sensitivity and the historical random split.
- Compare a mean baseline, regularised linear model and Random Forest.
- For each model compare controls alone against the same controls plus greenspace
  on exactly the same rows and folds. Report change in MAE, RMSE and R2, along
  with fold variation and out-of-fold predictions.
- Fit imputation, scaling and optional feature selection within training folds;
  use inner validation for tuning and reserve outer folds for evaluation.
- Exclude target-derived features. Inspect held-out residual maps and spatial
  autocorrelation. Record block size and test sensitivity to spatial separation.

### 5. Interpret and publish

- Calculate held-out permutation importance, including grouped greenspace
  importance where correlated measurements can mask individual contributions.
- Treat deprivation interactions and model response curves as associations.
  Demographic neighbourhood features do not establish individual risk or cause.
- Publish methods, provenance, sample exclusions and uncertainty alongside results.
- Build the map/app from the validated outputs, exposing years and missingness.

## Method references

- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/modules/permutation_importance.html
- https://scikit-learn.org/stable/modules/cross_validation.html

## Immediate deliverable

A target reconciliation and sample audit, followed by one versioned analysis-table
builder. Do not start hyperparameter tuning before target year, geography and
feature eligibility are recorded.
