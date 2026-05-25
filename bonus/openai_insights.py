import os

from openai import OpenAI, OpenAIError

from bonus.config import OPENAI_MODEL
from bonus.prompt import GLOBAL_INSIGHT_PROMPT_TEMPLATE, INSIGHT_PROMPT_TEMPLATE


def has_openai_key() -> bool:
    """Return True when the OpenAI API key is available in the environment."""
    return bool(os.getenv("OPENAI_API_KEY"))


def build_route_fallback(route_stats: dict[str, float | int | str]) -> str:
    """Create a deterministic route summary when the API is unavailable."""
    return (
        "AI insight unavailable: OPENAI_API_KEY is missing or the OpenAI API "
        "could not be reached.\n\n"
        f"Résumé voyageur : la liaison {route_stats['route']} couvre la période "
        f"{route_stats['period_start']} -> {route_stats['period_end']} avec "
        f"{route_stats['sample_size']} observations. Son retard moyen est de "
        f"{route_stats['route_average_delay']} minutes contre "
        f"{route_stats['global_average_delay']} minutes en moyenne globale.\n"
        f"Fiabilité historique : {route_stats['risk_level']}.\n"
        "Marge conseillée : prévoir du temps supplémentaire avant une "
        "correspondance courte ou un rendez-vous important.\n"
        "Conseil pratique : si votre horaire est contraint, privilégiez une "
        "correspondance plus large ou un train plus tôt quand c'est possible.\n"
        "Limite : cette synthèse décrit des tendances historiques agrégées, "
        "pas le retard exact d'un trajet individuel."
    )


def build_global_fallback(global_stats: dict[str, object]) -> str:
    """Create a deterministic network summary when the API is unavailable."""
    top_routes = global_stats.get("top_delayed_routes", [])
    top_route = top_routes[0]["route"] if top_routes else "N/A"
    punctuality_rate = global_stats["punctuality_rate_under_5_min"]

    return (
        "AI insight unavailable: OPENAI_API_KEY is missing or the OpenAI API "
        "could not be reached.\n\n"
        f"Résumé voyageur : les données couvrent {global_stats['period_start']} -> "
        f"{global_stats['period_end']} avec {global_stats['rows']} lignes et "
        f"{global_stats['routes']} routes. Le retard moyen global est de "
        f"{global_stats['average_arrival_delay']} minutes, avec un taux de "
        f"ponctualité sous 5 minutes de {punctuality_rate}.\n"
        f"Liaison historiquement la plus sensible : {top_route}.\n"
        "Conseil pratique : pour les trajets avec correspondance ou contrainte "
        "horaire, consulter les liaisons les plus sensibles et garder une marge.\n"
        "Limite : cette synthèse se base sur l'historique agrégé et ne remplace "
        "pas les informations temps réel le jour du départ."
    )


def generate_travel_advice(route_stats: dict[str, float | int | str]) -> str:
    """Generate passenger advice for one route, with a local fallback."""
    if not has_openai_key():
        return build_route_fallback(route_stats)

    client = OpenAI()
    prompt = INSIGHT_PROMPT_TEMPLATE.format(route_stats=route_stats)

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.3,
        )
        return response.output_text
    except OpenAIError:
        # Keep the dashboard usable during network, quota or authentication issues.
        return build_route_fallback(route_stats)


def generate_global_advice(global_stats: dict[str, object]) -> str:
    """Generate passenger advice for the whole network, with a local fallback."""
    if not has_openai_key():
        return build_global_fallback(global_stats)

    client = OpenAI()
    prompt = GLOBAL_INSIGHT_PROMPT_TEMPLATE.format(global_stats=global_stats)

    try:
        response = client.responses.create(
            model=OPENAI_MODEL,
            input=prompt,
            temperature=0.3,
        )
        return response.output_text
    except OpenAIError:
        # The fallback mirrors the prompt structure without inventing new numbers.
        return build_global_fallback(global_stats)
