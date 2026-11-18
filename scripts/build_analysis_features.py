"""Derive interpretable features from the combined analysis table."""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
INPUT_PATH = DATA_DIR / "analysis_table_2021.csv"
OUTPUT_PATH = DATA_DIR / "analysis_features_2021.csv"


def proportion(
    data: pd.DataFrame,
    numerator_columns: list[str],
    denominator_column: str,
) -> pd.Series:
    """Calculate a proportion, rejecting invalid counts or denominators."""
    counts = data[numerator_columns].apply(
        pd.to_numeric,
        errors="raise",
    )
    denominator = pd.to_numeric(
        data[denominator_column],
        errors="raise",
    )

    if not np.isfinite(counts.to_numpy()).all():
        raise ValueError(f"Missing or infinite counts: {numerator_columns}")

    if not np.isfinite(denominator.to_numpy()).all():
        raise ValueError(f"Invalid denominator: {denominator_column}")

    if counts.lt(0).any().any():
        raise ValueError(f"Negative counts: {numerator_columns}")

    if denominator.le(0).any():
        raise ValueError(f"Non-positive denominator: {denominator_column}")

    numerator = counts.sum(axis=1)
    result = numerator / denominator

    if result.lt(0).any() or result.gt(1).any():
        raise ValueError(
            f"Proportions outside 0–1: {numerator_columns}"
        )

    return result


def main() -> None:
    data = pd.read_csv(INPUT_PATH)

    if (
        len(data) != 4988
        or data["LSOA_Code"].isna().any()
        or data["LSOA_Code"].duplicated().any()
    ):
        raise ValueError("Invalid study-area identifiers or row count.")

    # Use totals specific to each Census table.
    definitions = {
        "higher_education_share": (
            ["education_Level 4 qualifications or above"],
            "education_Total: All usual residents aged 16 years and over",
        ),
        "no_qualifications_share": (
            ["education_No qualifications"],
            "education_Total: All usual residents aged 16 years and over",
        ),
        "professional_share": (
            [
                "occupation_1. Managers, directors and senior officials",
                "occupation_2. Professional occupations",
                "occupation_3. Associate professional and technical occupations",
            ],
            (
                "occupation_Total: All usual residents aged 16 years and over "
                "in employment the week before the census"
            ),
        ),
        "rented_household_share": (
            ["tenure_Social rented", "tenure_Private rented"],
            "tenure_Total: All households",
        ),
        "social_rented_share": (
            ["tenure_Social rented"],
            "tenure_Total: All households",
        ),
        "private_rented_share": (
            ["tenure_Private rented"],
            "tenure_Total: All households",
        ),
        "flat_share": (
            [
                "property_In a purpose-built block of flats or tenement",
                "property_Part of a converted or shared house, including bedsits",
                (
                    "property_Part of another converted building, "
                    "for example, former school, church or warehouse"
                ),
                (
                    "property_In a commercial building, for example, "
                    "in an office building, hotel or over a shop"
                ),
            ],
            "property_Total",
        ),
        "age_15_29_share": (
            [
                "age_Aged 15 to 19 years",
                "age_Aged 20 to 24 years",
                "age_Aged 25 to 29 years",
            ],
            "age_Total",
        ),
        "age_65_plus_share": (
            [
                "age_Aged 65 to 69 years",
                "age_Aged 70 to 74 years",
                "age_Aged 75 to 79 years",
                "age_Aged 80 to 84 years",
                "age_Aged 85 years and over",
            ],
            "age_Total",
        ),
        "asian_share": (
            ["ethnicity_Asian, Asian British or Asian Welsh"],
            "ethnicity_Total: All usual residents",
        ),
        "black_share": (
            ["ethnicity_Black, Black British, Black Welsh, Caribbean or African"],
            "ethnicity_Total: All usual residents",
        ),
    }

    features = pd.DataFrame(index=data.index)

    for name, (numerators, denominator) in definitions.items():
        features[name] = proportion(data, numerators, denominator)

    population = pd.to_numeric(data["age_Total"], errors="raise")
    area = pd.to_numeric(data["lsoa_area_m2"], errors="raise")

    if (
        not np.isfinite(population.to_numpy()).all()
        or not np.isfinite(area.to_numpy()).all()
        or population.le(0).any()
        or area.le(0).any()
    ):
        raise ValueError("Invalid population or LSOA area.")

    # Convert square metres to square kilometres.
    features["population_density_per_km2"] = (
        population / (area / 1_000_000)
    )

    # Log transform reduces the scale difference between sparse
    # and dense neighbourhoods. No parameters are learned here.
    features["log_population_density"] = np.log1p(
        features["population_density_per_km2"]
    )

    # Preserve all source fields for auditing. The model will later
    # use an explicit feature list, not every numeric column.
    overlap = set(features.columns) & set(data.columns)

    if overlap:
        raise ValueError(f"Feature names already exist: {sorted(overlap)}")

    result = pd.concat([data, features], axis=1)

    if not np.isfinite(features.to_numpy()).all():
        raise ValueError("Derived features contain missing or infinite values.")

    print("DERIVED FEATURE SUMMARY")
    print(
        features.describe()
        .loc[["count", "mean", "std", "min", "max"]]
        .T.round(3)
        .to_string()
    )

    merton = result["LAD_Name"].eq("Merton")

    print("\nMERTON COVERAGE")
    print(f"Neighbourhoods: {merton.sum():,}")
    print(
        "Missing derived feature values: "
        f"{result.loc[merton, features.columns].isna().sum().sum():,}"
    )

    print("\nFINAL OUTPUT")
    print(f"Rows: {len(result):,}")
    print(f"Derived features: {len(features.columns)}")
    print(f"Observed targets: {result['SAMHI_2021'].notna().sum():,}")

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()