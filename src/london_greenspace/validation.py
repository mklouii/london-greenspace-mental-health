"""Minimal LSOA identifier checks; expand during data-pipeline refactor."""
import pandas as pd


def assert_unique_lsoa(frame: pd.DataFrame, key: str = "LSOA21CD") -> None:
    if key not in frame.columns:
        raise ValueError(f"Missing LSOA key: {key}")
    if frame[key].isna().any():
        raise ValueError(f"Null LSOA codes in {key}")
    if frame[key].duplicated().any():
        raise ValueError(f"Duplicate LSOA codes in {key}")
