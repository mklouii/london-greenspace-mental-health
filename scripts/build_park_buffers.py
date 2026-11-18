"""Calculate public park coverage within 500 m and 1 km buffers."""

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from build_greenspace import load_greenspace
from shapely.geometry import box

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_PATH = DATA_DIR / "park_buffers_2021_lsoa.csv"

RADII_M = (500, 1000)


def main() -> None:
    # The existing greenspace loader uses project-relative raw paths.
    if Path.cwd().resolve() != PROJECT_ROOT:
        raise ValueError("Run this script from the project root.")

    lsoas = gpd.read_file(DATA_DIR / "london_lsoa_2021.gpkg")

    if lsoas.crs is None or lsoas.crs.to_epsg() != 27700:
        raise ValueError("LSOAs must use EPSG:27700.")

    if (
        len(lsoas) != 4988
        or lsoas["LSOA_Code"].isna().any()
        or lsoas["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid study-area coverage.")

    if (
        lsoas.geometry.isna().any()
        or lsoas.geometry.is_empty.any()
        or not lsoas.geometry.is_valid.all()
    ):
        raise ValueError("Invalid LSOA geometry.")

    # Reuse the existing validated loader and duplicate-site checks.
    # Importantly, these sites have NOT been clipped to London.
    sites = load_greenspace()

    parks = sites.loc[
        sites["function"].eq("Public Park Or Garden"),
        ["id", "geometry"],
    ].copy()

    if parks.empty:
        raise ValueError("No public park polygons found.")

    if parks.crs != lsoas.crs:
        raise ValueError("Park and LSOA coordinate systems differ.")

    origins = lsoas.geometry.representative_point()

    # The loader uses OS tiles TQ and TL. Together they cover this
    # British National Grid rectangle. Reject buffers extending beyond
    # it rather than treating unobserved areas as having no parks.
    tile_coverage = box(500000, 100000, 600000, 300000)
    outer_buffers = origins.buffer(max(RADII_M), quad_segs=64)

    covered = outer_buffers.apply(tile_coverage.covers)

    if not covered.all():
        affected = lsoas.loc[~covered, "LSOA_Code"].tolist()
        raise ValueError(
            "Buffers extend beyond the supplied TQ/TL tiles. "
            f"Additional tiles required for: {affected[:10]}"
        )

    spatial_index = parks.sindex
    records = []

    for position, (code, origin) in enumerate(
        zip(lsoas["LSOA_Code"], origins, strict=True),
        start=1,
    ):
        record = {"LSOA_Code": code}

        for radius in RADII_M:
            buffer = origin.buffer(radius, quad_segs=64)

            candidates = spatial_index.query(
                buffer,
                predicate="intersects",
            )

            if len(candidates) == 0:
                park_area = 0.0
            else:
                # Union first so overlapping park polygons are not
                # counted more than once.
                nearby_parks = parks.iloc[candidates].geometry.union_all()
                park_area = nearby_parks.intersection(buffer).area

            record[f"park_area_{radius}m_m2"] = park_area
            record[f"park_coverage_{radius}m_pct"] = (
                100 * park_area / buffer.area
            )

        records.append(record)

        if position % 1000 == 0:
            print(f"Processed {position:,} / {len(lsoas):,}", flush=True)

    result = (
        pd.DataFrame(records)
        .sort_values("LSOA_Code")
        .reset_index(drop=True)
    )

    numeric = result.drop(columns="LSOA_Code")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Missing or infinite buffer measurements.")

    for radius in RADII_M:
        column = f"park_coverage_{radius}m_pct"

        if not result[column].between(0, 100.000001).all():
            raise ValueError(f"{column} is outside 0–100%.")

    # Larger buffers must contain at least as much park area.
    # Coverage percentages need not increase, because total area grows.
    if (
        result["park_area_1000m_m2"] + 1e-6
        < result["park_area_500m_m2"]
    ).any():
        raise ValueError("Park area decreases in the larger buffer.")

    result.to_csv(OUTPUT_PATH, index=False)

    print("\nBUFFER COVERAGE SUMMARY")
    coverage_columns = [
        f"park_coverage_{radius}m_pct"
        for radius in RADII_M
    ]
    print(
        result[coverage_columns]
        .describe()
        .round(3)
        .to_string()
    )

    print("\nNEIGHBOURHOODS WITH ZERO MAPPED PARK AREA")
    for radius in RADII_M:
        count = result[f"park_area_{radius}m_m2"].eq(0).sum()
        print(f"{radius} m: {count:,}")

    print(f"\nSaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()