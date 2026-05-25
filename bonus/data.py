from pathlib import Path

import pandas as pd

from bonus.config import DATASET_PATH


def load_cleaned_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load the cleaned CSV and parse Date for period-based filtering."""
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def filter_by_period(df: pd.DataFrame, period: str | None) -> pd.DataFrame:
    """Filter rows by year (YYYY), month (YYYY-MM), or keep all rows."""
    if period is None:
        return df

    if len(period) == 4:
        # Year-level filter used by the Streamlit selectbox and CLI.
        filtered_df = df[df["Date"].dt.year == int(period)]
    elif len(period) == 7:
        # Month-level filter preserves the monthly granularity of the dataset.
        filtered_df = df[df["Date"].dt.to_period("M").astype(str) == period]
    else:
        raise ValueError("Period must use YYYY or YYYY-MM format.")

    if filtered_df.empty:
        raise ValueError(f"No data found for period '{period}'.")

    return filtered_df
