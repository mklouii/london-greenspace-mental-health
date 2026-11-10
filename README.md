# London Greenspace and Mental Health

Reproducible geospatial data science project based on the MSc dissertation *Quantifying the Link between Urban Green Space and Mental Health: A Machine Learning Analysis of London’s Neighbourhoods* (2025).

## Status
Project foundation only. The supplied original notebooks are archived under `notebooks/original/`; no cleaned pipeline or validated model has been implemented yet.

## Research
Study the association between greenspace access and neighbourhood-level SAMHI across London LSOAs, accounting for deprivation, crime, housing and demographic characteristics. Predictive associations are **not causal effects**.

## Getting started (VS Code)
1. Open this folder in VS Code; install Python and Jupyter extensions.
2. Create a virtual environment: `python -m venv .venv`.
3. Activate: macOS/Linux `source .venv/bin/activate`; Windows PowerShell `.venv\Scripts\Activate.ps1`.
4. Install: `python -m pip install -e '.[dev]'`.
5. Select `.venv` as Python interpreter and notebook kernel.
6. Run `python -m pytest`.

Geospatial dependencies may require a compatible Python environment; start with Python 3.11 or 3.12. No source datasets are bundled in this starter. Store locally under `data/` (ignored by Git).

## Next steps
- Inventory each notebook's source files, outputs and execution order.
- Build validated cleaning functions with input/output schemas.
- Rebuild geospatial features and compare to saved GeoPackage.
- Reproduce baseline EDA and Random Forest, then test spatial validation and target-lag leakage.

## Data provenance
Source datasets: ONS Census and boundaries, OS greenspace, SAMHI, IMD, Police.uk crime, Land Registry HPI. Verify original download URLs, licensing, geographic vintages and dates before publishing. Do not commit raw datasets or large model artifacts.
