import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from bonus.config import TARGET_COL
from bonus.data import filter_by_period
from bonus.openai_insights import (
    generate_global_advice,
    generate_travel_advice,
    has_openai_key,
)
from bonus.routes import select_route
from bonus.stats import build_global_stats, build_route_stats

BASE_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = BASE_DIR / "cleaned_dataset.csv"
MODEL_PATH = BASE_DIR / "model.joblib"


@st.cache_data
def load_data() -> pd.DataFrame:
    try:
        return pd.read_csv(DATASET_PATH)
    except Exception:
        return pd.DataFrame()


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except Exception:
        return None


@st.cache_data(show_spinner=False)
def get_global_advice(global_stats: dict[str, object]) -> str:
    return generate_global_advice(global_stats)


@st.cache_data(show_spinner=False)
def get_route_advice(route_stats: dict[str, float | int | str]) -> str:
    return generate_travel_advice(route_stats)


def build_period_options(ai_df: pd.DataFrame) -> list[str]:
    years = sorted(ai_df["Date"].dt.year.dropna().astype(int).unique())
    months = sorted(ai_df["Date"].dt.to_period("M").astype(str).unique())
    return ["Toutes les périodes", *[str(year) for year in years], *months]


def prepare_ai_dataframe(source_df: pd.DataFrame) -> pd.DataFrame:
    ai_df = source_df.copy()
    ai_df["Date"] = pd.to_datetime(ai_df["Date"], errors="coerce")
    return ai_df.dropna(subset=["Date"])


def show_global_ai_section(ai_df: pd.DataFrame) -> None:
    stats = build_global_stats(ai_df)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Retard moyen", f"{stats['average_arrival_delay']} min")
    with col2:
        st.metric("Retard médian", f"{stats['median_arrival_delay']} min")
    with col3:
        punctuality = float(stats["punctuality_rate_under_5_min"]) * 100
        st.metric("Ponctualité < 5 min", f"{punctuality:.1f}%")
    with col4:
        st.metric("Routes analysées", stats["routes"])

    top_routes = pd.DataFrame(stats["top_delayed_routes"])
    top_stations = pd.DataFrame(stats["top_delayed_departure_stations"])

    col_routes, col_stations = st.columns(2)
    with col_routes:
        st.subheader("Routes les plus sensibles")
        st.dataframe(top_routes, hide_index=True, use_container_width=True)
    with col_stations:
        st.subheader("Gares de départ les plus sensibles")
        st.dataframe(top_stations, hide_index=True, use_container_width=True)

    if st.button("Générer une synthèse IA globale"):
        with st.spinner("Analyse IA en cours..."):
            st.markdown(get_global_advice(stats))


def show_route_ai_section(ai_df: pd.DataFrame) -> None:
    routes = sorted(ai_df["route"].dropna().unique())
    default_route = select_route(ai_df) if routes else ""
    default_index = routes.index(default_route) if default_route in routes else 0

    route = st.selectbox("Liaison à analyser", routes, index=default_index)
    route_stats = build_route_stats(ai_df, route)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Observations", route_stats["sample_size"])
    with col2:
        st.metric("Retard moyen route", f"{route_stats['route_average_delay']} min")
    with col3:
        st.metric("Retard moyen global", f"{route_stats['global_average_delay']} min")
    with col4:
        st.metric("Risque historique", route_stats["risk_level"])

    route_df = ai_df[ai_df["route"] == route].sort_values("Date")
    monthly_route = (
        route_df.assign(month=route_df["Date"].dt.to_period("M").astype(str))
        .groupby("month", as_index=False)[TARGET_COL]
        .mean()
    )
    st.line_chart(monthly_route, x="month", y=TARGET_COL)

    if st.button("Générer le conseil IA pour cette liaison"):
        with st.spinner("Conseil IA en cours..."):
            st.markdown(get_route_advice(route_stats))


df = load_data()
artifact = load_model()

st.set_page_config(
    page_title="Projet ATTARDIS - SNCF Data Analysis",
    page_icon="🚄",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .hero-container {
        background: linear-gradient(135deg, #002244 0%, #0055A5 100%);
        padding: 60px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin-bottom: 30px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .hero-title {
        font-size: 3rem !important;
        font-weight: 800 !important;
        color: white !important;
        margin-bottom: 10px !important;
    }
    .hero-subtitle {
        font-size: 1.4rem !important;
        color: #e0f0ff !important;
        font-weight: 300 !important;
    }
    .feature-card {
        background-color: white;
        padding: 25px;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border-top: 4px solid #0055A5;
        height: 100%;
    }
    .feature-icon {
        font-size: 2rem;
        margin-bottom: 15px;
    }
    .feature-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 10px;
    }
    .feature-text {
        color: #4b5563;
        font-size: 0.95rem;
        line-height: 1.5;
    }
    </style>
""",
    unsafe_allow_html=True,
)

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/fr/a/a1/Logo_SNCF_%282011%29.svg",
    width=100,
)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Aller à :",
    [
        "🏠 Accueil & Vision",
        "📊 Analyse Exploratoire",
        "🧠 Modèle Prédictif",
        "🤖 Bonus IA",
        "📋 Documentation & Suivi",
    ],
)

# -------------------------------------------------------------
# PAGE 1 : ACCUEIL & LANDING PAGE
# -------------------------------------------------------------
if page == "🏠 Accueil & Vision":
    st.markdown(
        """
        <div class="hero-container">
            <h1 class="hero-title">Projet ATTARDIS</h1>
            <p class="hero-subtitle">
                SNCF Data Analysis Service — Predicting the Unpredictable
            </p>
        </div>
    """,
        unsafe_allow_html=True,
    )

    st.markdown("### 🚄 Notre Mission")
    st.info(
        "En tant que membres du nouveau Service d'Analyse de Données de "
        "la SNCF, notre objectif est d'optimiser l'efficacité du transport "
        "ferroviaire. Grâce au projet ATTARDIS, nous analysons les "
        "historiques de trafic pour découvrir les motifs cachés des retards "
        "et concevoir un modèle capable de les anticiper. Une meilleure "
        "prédiction, c'est un voyage plus serein pour des milliers de "
        "passagers. Merci Attardis !"
    )

    st.markdown("---")

    st.markdown("### 📊 Indicateurs Clés de Performance (Réseau Global)")

    if not df.empty:
        total_scheduled = int(df["Number of scheduled trains"].sum())
        total_cancelled = int(df["Number of cancelled trains"].sum())
        total_run = total_scheduled - total_cancelled
        total_delayed_arrival = int(df["Number of trains delayed at arrival"].sum())

        on_time = total_run - total_delayed_arrival
        punctuality = (on_time / total_run) * 100 if total_run > 0 else 0
        avg_delay = df["Average delay of all trains at arrival"].mean()

        val_punct = f"{punctuality:.1f}%"
        val_delay = f"{avg_delay:.1f} min"
        val_vol = f"{total_scheduled / 1e6:.2f}M"
    else:
        val_punct = "-1"
        val_delay = "-1"
        val_vol = "-1"

    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric(label="Taux de Ponctualité", value=val_punct, delta="")
    with col_stat2:
        st.metric(label="Retard Moyen", value=val_delay, delta="")
    with col_stat3:
        st.metric(label="Volume de Trajets Analysés", value=val_vol, delta="")
    with col_stat4:
        if artifact is not None:
            metrics = artifact.get("metrics", {})
            r2 = metrics.get("R2")
            r2_value = f"{r2:.3f}" if r2 is not None else "N/A"
            st.metric(
                label="Fiabilité du Modèle (R²)",
                value=r2_value,
                delta="GradientBoosting tuné",
            )
        else:
            st.metric(
                label="Fiabilité du Modèle (R²)",
                value="N/A",
                delta="model.joblib introuvable",
            )

    st.markdown("---")

    st.markdown("### 💡 Fonctionnalités de l'Application")
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">📊</div>
                <div class="feature-title">Exploration Globale</div>
                <div class="feature-text">
                    Visualisez la distribution des retards, comparez les
                    gares les plus critiques et analysez l'impact des heures
                    de pointe sur la régularité du trafic.
                </div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🧠</div>
                <div class="feature-title">Intelligence Prédictive</div>
                <div class="feature-text">
                    Saisissez les caractéristiques d'un trajet (origine,
                    destination, horaire, type de train) et laissez nos
                    algorithmes de Machine Learning estimer instantanément
                    le retard potentiel.
                </div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            """
            <div class="feature-card">
                <div class="feature-icon">🤖</div>
                <div class="feature-title">Conseils IA Bonus</div>
                <div class="feature-text">
                    Transformez les statistiques historiques en synthèses
                    voyageur et recommandations pratiques pour préparer une
                    liaison ou comprendre le réseau.
                </div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.success(
        "💡 Utilisez le menu latéral pour naviguer entre l'exploration de "
        "données, la prédiction et le bonus IA."
    )

# -------------------------------------------------------------
# PAGE 2 : ANALYSE EXPLORATOIRE (Placholder / Structure)
# -------------------------------------------------------------
elif page == "📊 Analyse Exploratoire":
    st.title("📊 Analyse Exploratoire des Données (EDA)")
    st.markdown(
        "Consultez les graphiques et visualisations issus du nettoyage de "
        "`dataset.csv`."
    )

    st.subheader("🎛️ Filtres Réseau")
    c1, c2 = st.columns(2)

    if not df.empty:
        gares = df["Departure station"].dropna().unique().tolist()
        services = df["Service"].dropna().unique().tolist()
    else:
        gares = ["-1"]
        services = ["-1"]

    with c1:
        st.selectbox("Gare de départ", gares)
    with c2:
        st.multiselect(
            "Type de Train", services, default=services[:1] if services else None
        )

    st.subheader("📈 Distribution des retards")
    if not df.empty and "Average delay of all trains at arrival" in df.columns:
        chart_data = df["Average delay of all trains at arrival"].dropna()
        st.bar_chart(chart_data.value_counts(bins=30).sort_index())
    else:
        chart_data = pd.DataFrame([-1], columns=["Retard (minutes)"])
        st.bar_chart(chart_data)
    st.caption("Graphique affichant la fréquence et la durée des retards constatés.")

# -------------------------------------------------------------
# PAGE 3 : MODÈLE PRÉDICTIF
# -------------------------------------------------------------
elif page == "🧠 Modèle Prédictif":
    st.title("🧠 Interface de Prédiction en Temps Réel")
    st.markdown(
        "Estimez le retard théorique d'un trajet à partir de notre modèle "
        "entraîné (`model.joblib`)."
    )

    if artifact is None:
        st.error(
            "Modèle introuvable. Exécutez `tardis_model.ipynb` pour générer "
            "`model.joblib`."
        )
    else:
        with st.form("prediction_form"):
            st.subheader("Saisie des caractéristiques du voyage")

            if not df.empty:
                origins = sorted(df["Departure station"].dropna().unique().tolist())
                dests = sorted(df["Arrival station"].dropna().unique().tolist())
            else:
                origins = ["-1"]
                dests = ["-1"]

            col_in1, col_in2 = st.columns(2)
            with col_in1:
                dep = st.selectbox("Origine", origins)
                arr = st.selectbox("Destination", dests)
            with col_in2:
                date_trajet = st.date_input("Date du voyage")
                st.slider("Heure de départ théorique", 0, 23, 14)

            submit = st.form_submit_button("Calculer la prédiction")

        if submit:
            model = artifact["model"]
            feature_columns = artifact["feature_columns"]
            input_row = pd.Series(0.0, index=feature_columns)

            ts = pd.Timestamp(date_trajet)
            input_row["year"] = ts.year
            input_row["month"] = ts.month
            input_row["quarter"] = ts.quarter
            input_row["is_weekend"] = int(ts.dayofweek >= 5)

            numeric_features = [
                "Average journey time",
                "Number of scheduled trains",
                "cancelled_rate",
                "departure_delay_rate",
            ]
            if not df.empty:
                numeric_features += [
                    col for col in df.columns if col.startswith("Pct delay")
                ]

            route_df = (
                df[(df["Departure station"] == dep) & (df["Arrival station"] == arr)]
                if not df.empty
                else pd.DataFrame()
            )

            for col in numeric_features:
                if col not in feature_columns:
                    continue
                source = route_df if not route_df.empty else df
                input_row[col] = source[col].median() if col in source.columns else 0.0

            dep_col = f"Departure station_{dep}"
            if dep_col in feature_columns:
                input_row[dep_col] = 1.0

            arr_col = f"Arrival station_{arr}"
            if arr_col in feature_columns:
                input_row[arr_col] = 1.0

            if not route_df.empty and "Service" in route_df.columns:
                service = route_df["Service"].mode().iloc[0]
            else:
                service = "NATIONAL"

            svc_col = f"Service_{service}"
            if svc_col in feature_columns:
                input_row[svc_col] = 1.0

            predicted_delay = float(model.predict(pd.DataFrame([input_row]))[0])

            st.subheader("🔮 Résultat de la Prédiction")
            col_res1, col_res2 = st.columns(2)
            with col_res1:
                st.metric(
                    label="Retard estimé à l'arrivée",
                    value=f"{predicted_delay:.1f} min",
                )
            with col_res2:
                st.metric(label="Service utilisé", value=service)

            if route_df.empty:
                st.info(
                    "Route inconnue dans l'historique — moyennes globales "
                    "utilisées comme approximation."
                )

# -------------------------------------------------------------
# PAGE 4 : BONUS IA
# -------------------------------------------------------------
elif page == "🤖 Bonus IA":
    st.title("🤖 Bonus IA - Conseils voyageurs")
    st.markdown(
        "Cette page reprend les données du dashboard et ajoute une synthèse IA "
        "orientée voyageur. Sans `OPENAI_API_KEY`, une synthèse locale de secours "
        "est affichée."
    )

    if df.empty:
        st.error("Impossible de charger `cleaned_dataset.csv`.")
    else:
        ai_df = prepare_ai_dataframe(df)
        period_options = build_period_options(ai_df)

        col_filter, col_status = st.columns([2, 1])
        with col_filter:
            selected_period = st.selectbox("Période analysée", period_options)
            period = (
                None if selected_period == "Toutes les périodes" else selected_period
            )
        with col_status:
            if has_openai_key():
                st.success("OPENAI_API_KEY détectée")
            else:
                st.warning("Fallback local actif")

        filtered_ai_df = filter_by_period(ai_df, period)
        tab_global, tab_route = st.tabs(["Synthèse réseau", "Conseil par liaison"])

        with tab_global:
            show_global_ai_section(filtered_ai_df)

        with tab_route:
            show_route_ai_section(filtered_ai_df)

# -------------------------------------------------------------
# PAGE 5 : DOCUMENTATION & SUIVI
# -------------------------------------------------------------
elif page == "📋 Documentation & Suivi":
    st.title("📋 Documentation & Structure du Projet")
    st.markdown("Status des files d'ATTARDIS.")

    st.markdown("""
    | Fichier | Rôle | Statut |
    | :--- | :--- | :--- |
    | `requirements.txt` | Dépendances du projet | ✅ Prêt |
    | `tardis_eda.ipynb` | Notebook de nettoyage et d'exploration | ✅ Prêt |
    | `cleaned_dataset.csv` | Dataset traité issu de l'EDA | ✅ Prêt |
    | `tardis_model.ipynb` | Entraînement et sélection du modèle | ✅ Prêt |
    | `model.joblib` | Fichier du modèle sérialisé (GradientBoosting) | ✅ Prêt |
    | `tardis_dashboard.py` | Application Streamlit principale | ✅ Prêt |
    | `bonus/tardis_dashboard_bonus.py` | Dashboard principal + bonus IA | ✅ Prêt |
    | `README.md` | Guide d'installation et d'utilisation | ✅ Prêt |
    """)
