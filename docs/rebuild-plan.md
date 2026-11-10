# Rebuild plan

## Original baseline
Retain original notebooks unchanged. Record original SAMHI target, model feature list, split seed, metrics, charts and geospatial transformations before refactoring.

## Critical checks
1. Are SAMHI spatial lag values calculated from held-out labels? If so, remove or reconstruct using strictly available training information.
2. Compare random split vs geographically blocked validation.
3. Ensure feature selection and imputation are fit on training folds only.
4. Check 2011/2021 LSOA vintage and IMD geographic crosswalk.
5. Check greenspace buffer area, nearest distance and coordinate reference system.
6. Reconcile reported 12-month HPI change with any decade-long change used in code.
7. Do not interpret predictive feature importance as causal independent effect.

## Branches
main -> feature/project-setup -> feature/data-cleaning -> feature/geospatial-pipeline -> feature/eda -> feature/modelling. Merge each completed feature branch through a pull request.
