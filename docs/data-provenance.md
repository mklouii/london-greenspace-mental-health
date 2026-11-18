# Data provenance

## Study area
4,988 LSOAs across London's 32 boroughs, excluding City of London.
Geography: 2021 LSOAs.
Boundary product: ONS full-resolution clipped (BFC) 2021 boundaries.

## Mental health outcome
Source: Small Area Mental Health Index (SAMHI).
Selected observation: samhi_index.2021.
Source geography: 2011 LSOAs.
Direct assignment restricted to unchanged 2011–2021 boundaries.

Observed targets: 4,653.
Missing targets following boundary changes: 335.
No target imputation.

The original dissertation dataset used 2022 scores on comparable
unchanged neighbourhoods, despite describing a 2021 outcome.

## Census
Observation year: 2021.
Geography: 2021 LSOAs.
Detailed ethnicity and tenure categories are unavailable for Merton.
Derived features use available broad categories and appropriate totals.

## Deprivation
Observation: English Indices of Deprivation 2019.
Primary model control: income deprivation.
Direct assignment restricted to unchanged boundaries.

## Greenspace
Source: OS Open Greenspace.
Tiles: TQ and TL.
Release date: unverified.

Project park shapefiles match the local downloads in:
- OS Open Greenspace (ESRI Shape File) TQ 3
- OS Open Greenspace (ESRI Shape File) TL 2

Supplied README files do not establish the release date.
The greenspace snapshot must not be described as a verified 2021 exposure.

Park classification: Public Park Or Garden.
Distances: straight-line distance to qualifying pedestrian entrances.
Origins: geometric representative points inside LSOA polygons.
Buffer coverage: overlap-safe park area within 500 m and 1 km circles.
Origins are not population-weighted; buffers are not walking catchments.

## Crime
Rebuilt against full-resolution boundaries.
Annual summary: May 2024–April 2025.
Excluded from the primary 2021 models because of temporal mismatch.

## Prescriptions and HPI
Excluded from the primary models.
Practice-location prescribing does not represent residents' home LSOAs.
HPI is outside the current project scope.