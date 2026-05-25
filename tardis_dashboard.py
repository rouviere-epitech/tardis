import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "cleaned_dataset.csv"
MODEL_PATH = BASE_DIR / "model.joblib"


@st.cache_data
def load_data():
    """Load the cleaned dataset produced by tardis_eda.ipynb."""
    try:
        df = pd.read_csv(DATASET_PATH)
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
        return df, None
    except Exception as exc:
        return pd.DataFrame(), str(exc)


@st.cache_resource
def load_model():
    """Load the trained model artifact produced by tardis_model.ipynb."""
    try:
        return joblib.load(MODEL_PATH), None
    except Exception as exc:
        return None, str(exc)


# Streamlit configuration must be declared before building the page content.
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

df, data_error = load_data()
artifact, model_error = load_model()
if data_error:
    st.error(f"Impossible de charger `cleaned_dataset.csv` : {data_error}")
elif df.empty:
    st.error("`cleaned_dataset.csv` est vide.")

st.sidebar.image(
    "https://upload.wikimedia.org/wikipedia/fr/a/a1/Logo_SNCF_%282011%29.svg", width=100
)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Aller à :",
    [
        "🏠 Accueil & Vision",
        "📊 Analyse Exploratoire",
        "🧠 Modèle Prédictif",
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
        # Punctuality is computed from operated trains, not from cancelled trains.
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
        val_punct = "N/A"
        val_delay = "N/A"
        val_vol = "N/A"

    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.metric(label="Taux de Ponctualité", value=val_punct, delta="")
    with col_stat2:
        st.metric(label="Retard Moyen", value=val_delay, delta="")
    with col_stat3:
        st.metric(label="Volume de Trajets Analysés", value=val_vol, delta="")
    with col_stat4:
        if artifact is not None:
            # The model notebook stores the final regression metrics in the artifact.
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
                    gares les plus critiques et analysez les tendances
                    mensuelles de régularité du trafic.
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
                    destination, période, type de service) et laissez nos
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
                <div class="feature-icon">⏱️</div>
                <div class="feature-title">Explications du Modèle</div>
                <div class="feature-text">
                    Comprenez quelles variables historiques du trajet
                    influencent le plus la prédiction grâce aux importances
                    du modèle.
                </div>
            </div>
        """,
            unsafe_allow_html=True,
        )

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.success(
        "💡 Utilisez le menu latéral pour naviguer entre l'exploration de "
        "données et les outils de prédiction."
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
    c1, c2, c3, c4 = st.columns(4)

    if not df.empty:
        gares = sorted(df["Departure station"].dropna().unique().tolist())
        services = sorted(df["Service"].dropna().unique().tolist())
        routes = sorted(df["route"].dropna().unique().tolist())
        years = sorted(df["Date"].dt.year.dropna().astype(int).unique().tolist())
    else:
        gares = []
        services = []
        routes = []
        years = []

    with c1:
        gare_dep = st.selectbox("Gare de départ", ["Toutes"] + gares)
    with c2:
        type_train = st.multiselect(
            "Type de train", services, default=services if services else []
        )
    with c3:
        route = st.selectbox("Liaison", ["Toutes"] + routes)
    with c4:
        year = st.selectbox("Année", ["Toutes"] + [str(value) for value in years])

    filtered_df = df.copy()
    if not filtered_df.empty and gare_dep != "Toutes":
        filtered_df = filtered_df[filtered_df["Departure station"] == gare_dep]
    if not filtered_df.empty and type_train:
        filtered_df = filtered_df[filtered_df["Service"].isin(type_train)]
    if not filtered_df.empty and route != "Toutes":
        filtered_df = filtered_df[filtered_df["route"] == route]
    if not filtered_df.empty and year != "Toutes":
        filtered_df = filtered_df[filtered_df["Date"].dt.year == int(year)]

    st.subheader("📈 Distribution des retards")
    if (
        not filtered_df.empty
        and "Average delay of all trains at arrival" in filtered_df.columns
    ):
        chart_data = filtered_df["Average delay of all trains at arrival"].dropna()
        histogram = chart_data.value_counts(bins=30).sort_index().reset_index()
        histogram.columns = ["Retard moyen", "Observations"]
        histogram["Retard moyen"] = histogram["Retard moyen"].astype(str)
        st.bar_chart(histogram, x="Retard moyen", y="Observations")
    else:
        st.warning("Aucune donnée disponible pour les filtres sélectionnés.")
    st.caption("Graphique affichant la fréquence et la durée des retards constatés.")

    if not filtered_df.empty:
        st.download_button(
            "Exporter les données filtrées",
            filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="tardis_filtered_data.csv",
            mime="text/csv",
        )

        station_summary = (
            filtered_df.groupby("Arrival station")[
                "Average delay of all trains at arrival"
            ]
            .mean()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )
        st.subheader("🏁 Gares d'arrivée les plus sensibles")
        st.bar_chart(
            station_summary,
            x="Arrival station",
            y="Average delay of all trains at arrival",
        )

        monthly_delay = (
            filtered_df.assign(
                year_month=filtered_df["Date"].dt.to_period("M").astype(str)
            )
            .groupby("year_month", as_index=False)[
                "Average delay of all trains at arrival"
            ]
            .mean()
            .sort_values("year_month")
        )
        st.subheader("📅 Évolution mensuelle du retard moyen")
        st.line_chart(
            monthly_delay,
            x="year_month",
            y="Average delay of all trains at arrival",
        )

        numeric_columns = [
            "Average journey time",
            "Number of scheduled trains",
            "Number of cancelled trains",
            "Number of trains delayed at departure",
            "Number of trains delayed at arrival",
            "Average delay of all trains at arrival",
            "cancelled_rate",
            "arrival_delay_rate",
            "departure_delay_rate",
        ]
        available_numeric = [col for col in numeric_columns if col in filtered_df]
        if len(filtered_df) > 1 and len(available_numeric) > 1:
            st.subheader("🔗 Corrélations principales")
            fig, ax = plt.subplots(figsize=(9, 5))
            sns.heatmap(
                filtered_df[available_numeric].corr(),
                cmap="coolwarm",
                center=0,
                ax=ax,
            )
            st.pyplot(fig)

# -------------------------------------------------------------
# PAGE 3 : MODÈLE PRÉDICTIF
# -------------------------------------------------------------
elif page == "🧠 Modèle Prédictif":
    st.title("🧠 Interface de Prédiction Historique")
    st.markdown(
        "Estimez le retard théorique d'un trajet à partir de notre modèle "
        "entraîné (`model.joblib`)."
    )

    if artifact is None:
        st.error(
            "Modèle introuvable. Exécutez `tardis_model.ipynb` pour générer "
            f"`model.joblib`. Détail : {model_error or 'artefact non disponible'}"
        )
    else:
        with st.form("prediction_form"):
            st.subheader("Saisie des caractéristiques du voyage")

            if not df.empty:
                origins = sorted(df["Departure station"].dropna().unique().tolist())
                dests = sorted(df["Arrival station"].dropna().unique().tolist())
                services = sorted(df["Service"].dropna().unique().tolist())
            else:
                origins = ["-1"]
                dests = ["-1"]
                services = ["NATIONAL"]

            col_in1, col_in2 = st.columns(2)
            with col_in1:
                dep = st.selectbox("Origine", origins)
                available_dests = (
                    sorted(
                        df.loc[df["Departure station"] == dep, "Arrival station"]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                    if not df.empty
                    else dests
                )
                arr = st.selectbox("Destination", available_dests or dests)
            with col_in2:
                date_trajet = st.date_input("Date du voyage")
                date_comparaison = st.date_input(
                    "Date de comparaison", value=date_trajet
                )
                available_services = (
                    sorted(
                        df.loc[
                            (df["Departure station"] == dep)
                            & (df["Arrival station"] == arr),
                            "Service",
                        ]
                        .dropna()
                        .unique()
                        .tolist()
                    )
                    if not df.empty
                    else services
                )
                service = st.selectbox("Service", available_services or services)

            submit = st.form_submit_button("Calculer la prédiction")

        if submit:
            model = artifact["model"]
            feature_columns = artifact["feature_columns"]

            numeric_features = [
                "Average journey time",
                "Number of scheduled trains",
            ]

            route_df = (
                df[
                    (df["Departure station"] == dep)
                    & (df["Arrival station"] == arr)
                    & (df["Service"] == service)
                ]
                if not df.empty
                else pd.DataFrame()
            )
            if route_df.empty and not df.empty:
                route_df = df[
                    (df["Departure station"] == dep) & (df["Arrival station"] == arr)
                ]

            def predict_for_date(date_value):
                # Start from a zero-filled row with the exact same columns and
                # order as the training matrix saved in model.joblib.
                input_row = pd.Series(0.0, index=feature_columns)
                ts = pd.Timestamp(date_value)
                period_start = pd.Timestamp(year=ts.year, month=ts.month, day=1)
                input_row["year"] = ts.year
                input_row["month"] = ts.month
                input_row["quarter"] = ts.quarter
                if "period_start_weekday" in feature_columns:
                    input_row["period_start_weekday"] = period_start.dayofweek
                if "is_peak_travel_month" in feature_columns:
                    input_row["is_peak_travel_month"] = int(ts.month in [7, 8, 12])

                # For route-level numeric features, prefer the historical median of
                # the selected route; fall back to the global median for unknown routes.
                for col in numeric_features:
                    if col not in feature_columns:
                        continue
                    source = route_df if not route_df.empty else df
                    input_row[col] = (
                        source[col].median() if col in source.columns else 0.0
                    )

                dep_col = f"Departure station_{dep}"
                if dep_col in feature_columns:
                    input_row[dep_col] = 1.0

                # One-hot encoded categorical inputs must match the dummy names
                # generated in tardis_model.ipynb.
                arr_col = f"Arrival station_{arr}"
                if arr_col in feature_columns:
                    input_row[arr_col] = 1.0

                svc_col = f"Service_{service}"
                if svc_col in feature_columns:
                    input_row[svc_col] = 1.0

                return float(model.predict(pd.DataFrame([input_row]))[0])

            predicted_delay = predict_for_date(date_trajet)
            comparison_delay = predict_for_date(date_comparaison)

            st.subheader("🔮 Résultat de la Prédiction")
            col_res1, col_res2, col_res3 = st.columns(3)
            with col_res1:
                st.metric(
                    label="Retard estimé à l'arrivée",
                    value=f"{predicted_delay:.1f} min",
                )
            with col_res2:
                delta = comparison_delay - predicted_delay
                st.metric(
                    label="Scénario comparatif",
                    value=f"{comparison_delay:.1f} min",
                    delta=f"{delta:+.1f} min",
                )
            with col_res3:
                st.metric(label="Service utilisé", value=service)

            if route_df.empty:
                st.info(
                    "Route inconnue dans l'historique — moyennes globales "
                    "utilisées comme approximation."
                )

            if hasattr(model, "feature_importances_"):
                importance_df = (
                    pd.DataFrame(
                        {
                            "Feature": feature_columns,
                            "Importance": model.feature_importances_,
                        }
                    )
                    .sort_values("Importance", ascending=False)
                    .head(10)
                )
                st.subheader("Facteurs les plus utilisés par le modèle")
                st.bar_chart(importance_df, x="Feature", y="Importance")

# -------------------------------------------------------------
# PAGE 4 : DOCUMENTATION & SUIVI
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
    | `tardis_dashboard.py` | Cette application Streamlit | ✅ Prêt |
    | `README.md` | Guide d'installation et d'utilisation | ✅ Prêt |
    """)
