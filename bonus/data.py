from pathlib import Path

import pandas as pd

from bonus.config import DATASET_PATH


def load_cleaned_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df


def filter_by_period(df: pd.DataFrame, period: str | None) -> pd.DataFrame:
    if period is None:
        return df

    if len(period) == 4:
        filtered_df = df[df["Date"].dt.year == int(period)]
    elif len(period) == 7:
        filtered_df = df[df["Date"].dt.to_period("M").astype(str) == period]
    else:
        raise ValueError("Period must use YYYY or YYYY-MM format.")

    if filtered_df.empty:
        raise ValueError(f"No data found for period '{period}'.")

    return filtered_df
