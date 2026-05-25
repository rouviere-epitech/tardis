import pandas as pd

from bonus.config import TARGET_COL


def build_route_stats(df: pd.DataFrame, route: str) -> dict[str, float | int | str]:
    """Build compact route statistics used by the route AI prompt."""
    route_df = df[df["route"] == route]
    if route_df.empty:
        raise ValueError(f"No data found for route '{route}'.")

    global_average_delay = float(df[TARGET_COL].mean())
    route_average_delay = float(route_df[TARGET_COL].mean())

    # Risk level is relative to the filtered period, not an absolute SNCF label.
    if route_average_delay > global_average_delay * 1.5:
        risk_level = "high"
    elif route_average_delay > global_average_delay:
        risk_level = "medium"
    else:
        risk_level = "low"

    return {
        "route": route,
        "period_start": str(route_df["Date"].min().date()),
        "period_end": str(route_df["Date"].max().date()),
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


def build_global_stats(df: pd.DataFrame) -> dict[str, object]:
    """Build network-level statistics used by the global AI prompt."""
    # Minimum row thresholds avoid highlighting routes/stations from tiny samples.
    top_routes = (
        df.groupby("route")
        .agg(rows=(TARGET_COL, "size"), average_delay=(TARGET_COL, "mean"))
        .query("rows >= 20")
        .sort_values("average_delay", ascending=False)
        .head(5)
    )
    top_stations = (
        df.groupby("Departure station")
        .agg(rows=(TARGET_COL, "size"), average_delay=(TARGET_COL, "mean"))
        .query("rows >= 30")
        .sort_values("average_delay", ascending=False)
        .head(5)
    )

    return {
        "period_start": str(df["Date"].min().date()),
        "period_end": str(df["Date"].max().date()),
        "rows": int(len(df)),
        "routes": int(df["route"].nunique()),
        "departure_stations": int(df["Departure station"].nunique()),
        "arrival_stations": int(df["Arrival station"].nunique()),
        "average_arrival_delay": float(round(df[TARGET_COL].mean(), 2)),
        "median_arrival_delay": float(round(df[TARGET_COL].median(), 2)),
        "punctuality_rate_under_5_min": float(round((df[TARGET_COL] <= 5).mean(), 3)),
        "average_cancelled_rate": float(round(df["cancelled_rate"].mean(), 3)),
        "average_arrival_delay_rate": float(round(df["arrival_delay_rate"].mean(), 3)),
        "dominant_delay_category": str(df["delay_category"].mode().iloc[0]),
        "top_delayed_routes": top_routes.round(2).reset_index().to_dict("records"),
        "top_delayed_departure_stations": top_stations.round(2)
        .reset_index()
        .to_dict("records"),
    }
