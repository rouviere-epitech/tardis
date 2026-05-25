import difflib

import pandas as pd

from bonus.config import TARGET_COL


def normalize_text(value: str) -> str:
    """Normalize route labels before exact or fuzzy matching."""
    return " ".join(value.upper().strip().split())


def select_route(df: pd.DataFrame, min_rows: int = 20) -> str:
    """Select the most delayed route with enough observations for a stable view."""
    route_summary = (
        df.groupby("route")
        .agg(rows=(TARGET_COL, "size"), average_delay=(TARGET_COL, "mean"))
        .query("rows >= @min_rows")
        .sort_values("average_delay", ascending=False)
    )
    if route_summary.empty:
        route_summary = (
            df.groupby("route")
            .agg(rows=(TARGET_COL, "size"), average_delay=(TARGET_COL, "mean"))
            .sort_values("average_delay", ascending=False)
        )
    if route_summary.empty:
        raise ValueError("No route is available for the selected period.")
    return str(route_summary.index[0])


def resolve_route(df: pd.DataFrame, requested_route: str) -> str:
    """Resolve a user route and suggest close matches when it is misspelled."""
    normalized_routes = {
        normalize_text(route): route for route in sorted(df["route"].dropna().unique())
    }
    normalized_request = normalize_text(requested_route)

    if normalized_request in normalized_routes:
        return str(normalized_routes[normalized_request])

    close_matches = difflib.get_close_matches(
        normalized_request,
        normalized_routes.keys(),
        n=3,
        cutoff=0.6,
    )
    if close_matches:
        # Keep suggestions in the original dataset spelling for easier copy/paste.
        suggestions = [normalized_routes[route] for route in close_matches]
        raise ValueError(
            f"Route '{requested_route}' was not found. Did you mean: {suggestions}?"
        )

    raise ValueError(f"Route '{requested_route}' was not found in the dataset.")
