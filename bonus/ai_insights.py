from pathlib import Path

import pandas as pd
from openai import OpenAI
from prompt import INSIGHT_PROMPT_TEMPLATE

DATASET_PATH = Path(__file__).resolve().parents[1] / "cleaned_dataset.csv"
TARGET_COL = "Average delay of all trains at arrival"


def load_cleaned_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def select_route(df: pd.DataFrame, min_rows: int = 20) -> str:
    route_summary = (
        df.groupby("route")
        .agg(rows=(TARGET_COL, "size"), average_delay=(TARGET_COL, "mean"))
        .query("rows >= @min_rows")
        .sort_values("average_delay", ascending=False)
    )
    return str(route_summary.index[0])


def build_route_stats(df: pd.DataFrame, route: str) -> dict[str, float | int | str]:
    route_df = df[df["route"] == route]
    global_average_delay = float(df[TARGET_COL].mean())
    route_average_delay = float(route_df[TARGET_COL].mean())

    if route_average_delay > global_average_delay * 1.5:
        risk_level = "high"
    elif route_average_delay > global_average_delay:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "route": route,
        "sample_size": int(len(route_df)),
        "route_average_delay": float(round(route_average_delay, 2)),
        "route_median_delay": float(round(route_df[TARGET_COL].median(), 2)),
        "global_average_delay": float(round(global_average_delay, 2)),
        "arrival_delay_rate": float(round(route_df["arrival_delay_rate"].mean(), 3)),
        "departure_delay_rate": float(
            round(route_df["departure_delay_rate"].mean(), 3)
        ),
        "cancelled_rate": float(round(route_df["cancelled_rate"].mean(), 3)),
        "dominant_delay_category": str(route_df["delay_category"].mode().iloc[0]),
        "risk_level": risk_level,
    }


def generate_travel_advice(route_stats: dict[str, float | int | str]) -> str:
    client = OpenAI()
    prompt = INSIGHT_PROMPT_TEMPLATE.format(route_stats=route_stats)

    response = client.responses.create(
        model="gpt-4o-mini",
        input=prompt,
        temperature=0.3,
    )
    return response.output_text


def main() -> None:
    df = load_cleaned_dataset()
    route = select_route(df)
    route_stats = build_route_stats(df, route)
    advice = generate_travel_advice(route_stats)

    print("Selected route:")
    print(route)
    print("\nRoute stats:")
    print(route_stats)
    print("\nAI advice:")
    print(advice)


if __name__ == "__main__":
    main()
