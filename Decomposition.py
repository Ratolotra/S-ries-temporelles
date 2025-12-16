import streamlit as st
import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import seasonal_decompose
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io


st.set_page_config(page_title="Décomposition de séries temporelles", layout="wide")
st.title("🔍 Décomposition de séries temporelles (Tendance + Saisonnalité + Résidu)")

# Sidebar
st.sidebar.header("Paramètres")
uploaded_file = st.sidebar.file_uploader("Choisissez un fichier CSV ou Excel", type=["csv", "xlsx"])

if uploaded_file is not None:
    # Lecture du fichier
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.write("### Aperçu des données")
    st.dataframe(df.head())

    # Sélection des colonnes
    date_col = st.sidebar.selectbox("Colonne de date", options=df.columns)
    value_col = st.sidebar.selectbox("Colonne de valeur (série)", options=df.columns)

    # Conversion en datetime
    try:
        df[date_col] = pd.to_datetime(df[date_col], dayfirst=True)
    except:
        st.error("Impossible de convertir la colonne de date. Vérifiez le format.")
        st.stop()

    df = df.set_index(date_col)[value_col].sort_index()
    df = df.dropna()  # on enlève les NaN

    if len(df) < 24:
        st.error("La série doit contenir au moins 2 périodes complètes pour la décomposition.")
        st.stop()

    # Fréquence (période saisonnière)
    freq_options = {
        "Quotidienne (saisonnalité hebdo)": 7,
        "Quotidienne (saisonnalité mensuelle)": 30,
        "Hebdomadaire": 52,
        "Mensuelle": 12,
        "Trimestrielle": 4,
        "Annuelle": 1,
        "Personnalisée": None
    }

    freq_name = st.sidebar.selectbox("Fréquence saisonnière", options=list(freq_options.keys()))
    period = freq_options[freq_name]

    if period is None:
        period = st.sidebar.number_input("Période saisonnière (ex: 12 pour mensuel)", min_value=2, value=12)

    # Type de modèle
    model = st.sidebar.radio("Modèle de décomposition", options=["additive", "multiplicative"])

    if model == "multiplicative" and (df <= 0).any():
        st.warning("Modèle multiplicatif impossible : il y a des valeurs ≤ 0. Passage en additif.")
        model = "additive"

    # Bouton de décomposition
    if st.sidebar.button("Lancer la décomposition"):
        with st.spinner("Décomposition en cours..."):
            decomposition = seasonal_decompose(df, model=model, period=period, extrapolate_trend='freq')

        # Résultats
        observed = decomposition.observed
        trend = decomposition.trend
        seasonal = decomposition.seasonal
        residual = decomposition.resid

        # DataFrame résultat
        result_df = pd.DataFrame({
            'Observed': observed,
            'Trend': trend,
            'Seasonal': seasonal,
            'Residual': residual
        })

        st.success("Décomposition terminée !")

        # Graphique interactif
        fig = make_subplots(
            rows=4, cols=1,
            subplot_titles=("Série observée", "Tendance", "Saisonnalité", "Résidus"),
            shared_xaxes=True,
            vertical_spacing=0.05
        )

        fig.add_trace(go.Scatter(x=observed.index, y=observed, name="Observée", line=dict(color="#636EFA")), row=1, col=1)
        fig.add_trace(go.Scatter(x=trend.index, y=trend, name="Tendance", line=dict(color="#EF553B")), row=2, col=1)
        fig.add_trace(go.Scatter(x=seasonal.index, y=seasonal, name="Saisonnalité", line=dict(color="#00CC96")), row=3, col=1)
        fig.add_trace(go.Scatter(x=residual.index, y=residual, name="Résidus", line=dict(color="#AB63FA")), row=4, col=1)

        fig.update_layout(height=900, title_text=f"Décomposition {model.capitalize()} (période = {period})")
        st.plotly_chart(fig, use_container_width=True)

        # Affichage des statistiques
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Moyenne observée", f"{observed.mean():.2f}")
        with col2:
            st.metric("Tendance finale", f"{trend.iloc[-period:].mean():.2f}")
        with col3:
            st.metric("Amplitude saisonnière", f"{(seasonal.max() - seasonal.min()):.2f}")
        with col4:
            st.metric("Écart-type résidus", f"{residual.std():.2f}")

        # Téléchargement
        st.markdown("### Télécharger les composants")
        csv = result_df.to_csv().encode()
        st.download_button(
            label="Télécharger les données décomposées (CSV)",
            data=csv,
            file_name=f"decomposition_{model}_period{period}.csv",
            mime="text/csv"
        )

else:
    st.info("👆 Chargez un fichier CSV ou Excel pour commencer.")
    st.markdown("""
    ### Format attendu
    - Une colonne de dates (ex: `date`, `mois`, `timestamp`)
    - Une colonne numérique (ex: `ventes`, `ca`, `trafic`)
    
    Exemple de données mensuelles :
    ```
    date,ventes
    2018-01-01,1200
    2018-02-01,1350
    ...
    ```
    """)