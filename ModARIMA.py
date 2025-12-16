# app_arima_with_default_data.py
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import statsmodels.api as sm
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
import pmdarima as pm
from datetime import datetime
import io

# =============================================
# DONNÉES PAR DÉFAUT (si pas de fichier chargé)
# =============================================
@st.cache_data
def load_default_data():
    np.random.seed(42)
    dates = pd.date_range("2019-01-01", periods=60, freq="MS")  # 5 ans mensuels
    trend = np.linspace(100_000, 250_000, 60)
    saison = 30_000 * np.sin(2 * np.pi * np.arange(60) / 12) + 15_000 * np.sin(2 * np.pi * np.arange(60) / 6)
    bruit = np.random.normal(0, 8_000, 60)
    ventes = trend + saison + bruit
    ventes = np.round(ventes).astype(int)
    ventes = np.maximum(ventes, 80_000)  # pas de valeurs négatives

    df = pd.DataFrame({
        "date": dates,
        "ventes": ventes
    })
    return df

# =============================================
# APPLICATION STREAMLIT
# =============================================
st.set_page_config(page_title="Décomposition + ARIMA/SARIMA", layout="wide")
st.title("Décomposition + ARIMA/SARIMA (avec données de démonstration)")

st.sidebar.header("Données d'entrée")
data_source = st.sidebar.radio("Source des données", ["Données de démonstration (par défaut)", "Charger mon fichier"])

if data_source == "Charger mon fichier":
    uploaded_file = st.sidebar.file_uploader("CSV ou Excel", type=["csv", "xlsx"])
    if uploaded_file is None:
        st.info("Chargez un fichier ou utilisez les données de démonstration à gauche.")
        st.stop()
    else:
        df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith('.csv') else pd.read_excel(uploaded_file)
else:
    st.success("Données de démonstration chargées (ventes mensuelles sur 5 ans)")
    df = load_default_data()

# Aperçu
st.write("### Aperçu des données")
st.dataframe(df.head(10))

# Sélection des colonnes (automatique si données par défaut)
if "date" in df.columns and "ventes" in df.columns:
    date_col = "date"
    value_col = "ventes"
else:
    date_col = st.sidebar.selectbox("Colonne date", df.columns)
    value_col = st.sidebar.selectbox("Colonne valeur", df.columns)

# Préparation de la série
df[date_col] = pd.to_datetime(df[date_col])
ts = df.set_index(date_col)[value_col].sort_index()
ts = ts.asfreq('MS' if ts.index.freq is None else None)  # force mensuel si non détecté
ts = ts.dropna()

if len(ts) < 24:
    st.error("Il faut au moins 24 observations")
    st.stop()

# Graphique rapide
st.line_chart(ts, use_container_width=True)

# =============================================
# ONGLETS
# =============================================
tab1, tab2, tab3 = st.tabs(["Décomposition", "ARIMA / SARIMA", "Prévisions"])

# ────────────────────── TAB 1 : Décomposition ──────────────────────
with tab1:
    st.subheader("Décomposition saisonnière")
    period = st.slider("Période saisonnière", 2, 52, 12)
    model_type = st.radio("Type de modèle", ["additive", "multiplicative"], horizontal=True)

    if st.button("Lancer la décomposition", key="dec"):
        with st.spinner("Calcul en cours..."):
            decomp = seasonal_decompose(ts, model=model_type, period=period, extrapolate_trend='freq')

        fig = make_subplots(rows=4, cols=1,
                            subplot_titles=("Série observée", "Tendance", "Saisonnalité", "Résidus"),
                            vertical_spacing=0.06)
        colors = ["#636EFA", "#EF553B", "#00CC96", "#AB63FA"]
        for i, component in enumerate([decomp.observed, decomp.trend, decomp.seasonal, decomp.resid]):
            fig.add_trace(go.Scatter(x=component.index, y=component, name=component.name,
                                     line=dict(color=colors[i])), row=i+1, col=1)
        fig.update_layout(height=800, title=f"Décomposition {model_type} - période = {period}")
        st.plotly_chart(fig, use_container_width=True)

# ────────────────────── TAB 2 : Modélisation ──────────────────────
with tab2:
    st.subheader("Modélisation ARIMA / SARIMA")

    method = st.radio("Méthode", ["Auto-ARIMA (recommandé)", "Paramètres manuels"])

    if method == "Auto-ARIMA (recommandé)":
        use_seasonal = st.checkbox("Modèle saisonnier SARIMA", value=True)
        if st.button("Lancer Auto-ARIMA"):
            with st.spinner("Recherche du meilleur modèle (cela peut prendre 10-30 secondes)..."):
                model_auto = pm.auto_arima(
                    ts,
                    seasonal=use_seasonal,
                    m=period if use_seasonal else 1,
                    start_p=0, max_p=4,
                    start_q=0, max_q=4,
                    d=None, max_d=2,
                    start_P=0, max_P=2,
                    D=None, max_D=1,
                    start_Q=0, max_Q=2,
                    stepwise=True,
                    trace=False,
                    error_action='ignore',
                    suppress_warnings=True,
                    n_jobs=-1
                )
                st.success(f"Meilleur modèle trouvé : {model_auto.summary().tables[0]}")
                st.code(str(model_auto.order) if not use_seasonal else f"SARIMA{model_auto.order}x{model_auto.seasonal_order}")
                fitted_model = model_auto

    else:
        col1, col2 = st.columns(2)
        with col1:
            p = st.slider("p (AR)", 0, 5, 2)
            d = st.slider("d (diff)", 0, 2, 1)
            q = st.slider("q (MA)", 0, 5, 2)
        with col2:
            seasonal = st.checkbox("SARIMA", True)
            if seasonal:
                P = st.slider("P", 0, 2, 1)
                D = st.slider("D", 0, 1, 1)
                Q = st.slider("Q", 0, 2, 1)
            else:
                P, D, Q = 0, 0, 0

        if st.button("Ajuster le modèle manuel"):
            with st.spinner("Ajustement..."):
                if seasonal:
                    model = SARIMAX(ts, order=(p,d,q), seasonal_order=(P,D,Q,period))
                else:
                    model = ARIMA(ts, order=(p,d,q))
                fitted_model = model.fit(disp=False)
                st.success("Modèle ajusté !")

    if 'fitted_model' in locals():
        st.write(fitted_model.summary())

# ────────────────────── TAB 3 : Prévisions ──────────────────────
with tab3:
    if 'fitted_model' in locals():
        st.subheader("Prévisions")
        horizon = st.slider("Nombre de périodes à prévoir", 1, 36, 12)

        forecast_result = fitted_model.get_forecast(steps=horizon)
        prev = forecast_result.predicted_mean
        conf = forecast_result.conf_int()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ts.index, y=ts, name="Historique"))
        fig.add_trace(go.Scatter(x=prev.index, y=prev, name="Prévision", line=dict(dash="dash")))
        fig.add_trace(go.Scatter(x=conf.index, y=conf.iloc[:,0], name="IC 95% bas", line=dict(width=0)))
        fig.add_trace(go.Scatter(x=conf.index, y=conf.iloc[:,1], name="IC 95% haut",
                                 fill='tonexty', fillcolor="rgba(0,176,246,0.2)"))
        fig.update_layout(title="Prévision ARIMA/SARIMA", height=600)
        st.plotly_chart(fig, use_container_width=True)

        # Téléchargement
        result_df = pd.DataFrame({
            "date": prev.index.strftime("%Y-%m-%d"),
            "prevision": prev.round(0).astype(int),
            "borne_inf": conf.iloc[:,0].round(0).astype(int),
            "borne_sup": conf.iloc[:,1].round(0).astype(int)
        })
        csv = result_df.to_csv(index=False).encode()
        st.download_button("Télécharger les prévisions (CSV)", csv, "prevision_arima.csv", "text/csv")
    else:
        st.info("Ajustez d'abord un modèle dans l'onglet 2")

st.caption("App créée avec Streamlit • Données de démonstration générées automatiquement")