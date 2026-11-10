from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/processed/census_2021.csv")


def main():
    """Display available Census predictors grouped by source."""
    df = pd.read_csv(DATA_PATH)

    for group in [
        "age",
        "education",
        "ethnicity",
        "occupation",
        "property",
        "tenure",
    ]:
        columns = [
            col for col in df.columns
            if col.startswith(f"{group}_")
        ]

        print(f"\n{group.upper()} ({len(columns)} columns)")

        for column in columns:
            print(f"  {column}")


if __name__ == "__main__":
    main()