import argparse
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from bonus.data import filter_by_period, load_cleaned_dataset
from bonus.openai_insights import generate_global_advice, generate_travel_advice
from bonus.routes import resolve_route
from bonus.stats import build_global_stats, build_route_stats


def parse_args() -> argparse.Namespace:
    """Parse CLI options for route-level or global AI insights."""
    parser = argparse.ArgumentParser(
        description="Generate an AI travel insight from cleaned SNCF delay data."
    )
    parser.add_argument(
        "route",
        nargs="?",
        help="Route to analyze, for example: 'ITALIE -> PARIS LYON'.",
    )
    parser.add_argument(
        "--period",
        help="Optional period filter using YYYY or YYYY-MM format.",
    )
    return parser.parse_args()


def print_route_insight(route: str, route_stats: dict[str, float | int | str]) -> None:
    """Print route statistics and the generated/fallback route advice."""
    advice = generate_travel_advice(route_stats)

    print("Selected route:")
    print(route)
    print("\nRoute stats:")
    print(route_stats)
    print("\nAI advice:")
    print(advice)


def print_global_insight(global_stats: dict[str, object]) -> None:
    """Print global statistics and the generated/fallback network advice."""
    advice = generate_global_advice(global_stats)

    print("Global stats:")
    print(global_stats)
    print("\nAI global advice:")
    print(advice)


def main() -> None:
    """Run the bonus CLI entrypoint."""
    args = parse_args()
    df = load_cleaned_dataset()
    filtered_df = filter_by_period(df, args.period)

    if args.route:
        # Route names are resolved with fuzzy suggestions for friendlier CLI usage.
        route = resolve_route(filtered_df, args.route)
        route_stats = build_route_stats(filtered_df, route)
        print_route_insight(route, route_stats)
        return

    global_stats = build_global_stats(filtered_df)
    print_global_insight(global_stats)


if __name__ == "__main__":
    main()
